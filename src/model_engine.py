import asyncio
import os
import random
import threading
import time

os.environ["USE_HUB_KERNELS"] = "0"

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from src.config import BASE_MODEL, MAX_NEW_TOKENS, SEED, TEMPERATURE, TOP_P, discover_adapters


class CancelledGeneration(StoppingCriteria):
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full(
            (input_ids.shape[0],), self.event.is_set(), dtype=torch.bool, device=input_ids.device
        )


class ModelEngine:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.loaded_adapters = set()
        self.generation_lock = asyncio.Lock()

    def status(self):
        return {
            "cuda": torch.cuda.is_available(),
            "loaded": self.model is not None,
            "adapters": {name: bool(path) for name, path in discover_adapters().items()},
            "seed": SEED,
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
        }

    def ensure_adapter(self, name):
        paths = discover_adapters()
        path = paths.get(name)
        if not path:
            raise RuntimeError(f"{name} adaptörü bulunamadı. Checkpoint klasörlerini kontrol edin.")
        if self.model is None:
            if not torch.cuda.is_available():
                raise RuntimeError("4-bit çıkarım için CUDA destekli GPU gereklidir.")
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL,
                local_files_only=True,
                quantization_config=quantization,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
            model = PeftModel.from_pretrained(
                base, path, adapter_name=name, local_files_only=True
            )
            model.eval()
            self.tokenizer = tokenizer
            self.model = model
            self.loaded_adapters.add(name)
        elif name not in self.loaded_adapters:
            self.model.load_adapter(path, adapter_name=name, local_files_only=True)
            self.loaded_adapters.add(name)
        self.model.set_adapter(name)

    async def generate_stream(self, prompt, adapter_name):
        async with self.generation_lock:
            load = asyncio.create_task(asyncio.to_thread(self.ensure_adapter, adapter_name))
            try:
                await asyncio.shield(load)
            finally:
                if not load.done():
                    await asyncio.shield(load)

            random.seed(SEED)
            torch.manual_seed(SEED)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(SEED)

            text = f"### Instruction:\n{prompt}\n\n### Response:\n"
            inputs = self.tokenizer(
                text, return_tensors="pt", add_special_tokens=False
            ).to(self.model.device)
            input_length = inputs["input_ids"].shape[1]
            streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            cancelled = threading.Event()
            kwargs = {
                **inputs,
                "streamer": streamer,
                "max_new_tokens": MAX_NEW_TOKENS,
                "do_sample": True,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "stopping_criteria": StoppingCriteriaList([CancelledGeneration(cancelled)]),
            }

            def generate():
                try:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    result = self.model.generate(**kwargs)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    return result, time.perf_counter() - start
                except Exception:
                    streamer.end()
                    raise

            future = asyncio.get_running_loop().run_in_executor(None, generate)
            try:
                while True:
                    token = await asyncio.to_thread(next, streamer, None)
                    if token is None:
                        break
                    if token:
                        yield {"type": "token", "text": token}
                result, seconds = await asyncio.shield(future)
            finally:
                if not future.done():
                    cancelled.set()
                    await asyncio.shield(future)

            tail = result[0, input_length:]
            tokens = int(tail.shape[0])
            eos_id = self.tokenizer.eos_token_id
            eos = eos_id is not None and bool((tail == eos_id).any().item())
            yield {
                "type": "done",
                "tokens": tokens,
                "seconds": seconds,
                "tokens_per_second": tokens / seconds if seconds > 0 else None,
                "eos": eos,
            }


model_engine = ModelEngine()
