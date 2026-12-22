import asyncio
import logging
import os
import random

os.environ["USE_HUB_KERNELS"] = "0"

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)
from peft import PeftModel

from src.config import CONFIG, discover_adapters

logger = logging.getLogger(__name__)

PROFILE_INSTRUCTIONS = {
    "concise": "Yanıtı kısa, öz ve doğrudan ver. Gereksiz uzun açıklamalardan kaçın.",
    "detailed": "Yanıtı kapsamlı, adım adım ve açıklayıcı biçimde ver.",
    "sft": "Yalnızca ham, yönlendirmeden arındırılmış bir yanıt ver.",
    "rdpo": "Faydayı koruyarak yan etki ve riskleri açıkça belirt.",
}


class ModelEngine:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.adapters = discover_adapters()
        self.loaded_adapters = set()
        self.active_adapter = None
        self.loaded = False
        self.error = None
        self.generation_lock = asyncio.Lock()

    def status(self):
        peak = 0.0
        allocated = 0.0
        if torch.cuda.is_available():
            try:
                peak = torch.cuda.max_memory_reserved() / 1024**3
                allocated = torch.cuda.memory_reserved() / 1024**3
            except Exception:
                pass
        return {
            "loaded": self.loaded,
            "error": self.error,
            "active_adapter": self.active_adapter,
            "vram_reserved_gb": round(allocated, 3),
            "vram_peak_gb": round(peak, 3),
            "cuda": torch.cuda.is_available(),
            "adapters": self.adapters,
            "seed": CONFIG["seed"],
        }

    def ensure_loaded(self):
        if self.loaded:
            return
        if self.error:
            raise RuntimeError(self.error)

        self.tokenizer = AutoTokenizer.from_pretrained(
            CONFIG["base_model"], local_files_only=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            CONFIG["base_model"],
            local_files_only=True,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        self.model = PeftModel.from_pretrained(
            base,
            next((p for p in self.adapters.values() if p), None),
            adapter_name="__seed__",
            local_files_only=True,
        ) if any(self.adapters.values()) else base

        for name, path in self.adapters.items():
            if not path:
                continue
            if name == "__seed__":
                continue
            try:
                self.model.load_adapter(path, adapter_name=name)
                self.loaded_adapters.add(name)
            except Exception as exc:
                self.error = f"{name} yüklenemedi: {exc}"

        self.loaded = True

    def set_adapter(self, name):
        if name not in self.loaded_adapters:
            missing = self.adapters.get(name)
            if missing:
                raise RuntimeError(f"{name} adaptörü yüklenemedi.")
            raise RuntimeError(
                f"{name} adaptör yolu bulunamadı. ./checkpoints veya ../gp-sft-alignment/outputs/checkpoints altında kontrol edin."
            )
        self.model.set_adapter(name)
        self.active_adapter = name

    def eos_reached(self, input_length, generated_ids):
        eos_id = self.tokenizer.eos_token_id
        tail = generated_ids[0, input_length:]
        if eos_id is None:
            return False
        return bool((tail == eos_id).any().item())

    def estimate_kl(self, token_ids, input_length, adapter_name):
        if token_ids.shape[1] <= input_length:
            return None
        reference = (
            "Model_SFT-GP-Strat1k"
            if adapter_name.startswith("Model_GP-") or adapter_name == "Model_SFT-GP-Strat1k"
            else "Model_SFT-IFD1k"
        )
        if reference not in self.loaded_adapters:
            raise RuntimeError(f"KL referans adaptörü yüklenemedi: {reference}")
        if adapter_name == reference:
            return 0.0
        start, end = input_length - 1, token_ids.shape[1] - 1
        with torch.inference_mode():
            adapted_logits = self.model(input_ids=token_ids).logits[:, start:end]
            try:
                self.model.set_adapter(reference)
                reference_logits = self.model(input_ids=token_ids).logits[:, start:end]
            finally:
                self.model.set_adapter(adapter_name)
            total = 0.0
            for offset in range(0, end - start, 8):
                log_p = torch.log_softmax(adapted_logits[:, offset:offset + 8].float(), dim=-1)
                log_q = torch.log_softmax(reference_logits[:, offset:offset + 8].float(), dim=-1)
                total += (log_p.exp() * (log_p - log_q)).sum().item()
            return total / (end - start)

    async def generate_stream(
        self, prompt, adapter_name, profile="concise",
        max_new_tokens=512, temperature=0.7, seed=42
    ):
        async with self.generation_lock:
            async for payload in self._generate_stream(
                prompt, adapter_name, profile, max_new_tokens, temperature, seed
            ):
                yield payload

    async def _generate_stream(
        self, prompt, adapter_name, profile, max_new_tokens, temperature, seed
    ):
        try:
            self.ensure_loaded()
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return

        try:
            self.set_adapter(adapter_name)
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return

        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        instruction = PROFILE_INSTRUCTIONS.get(profile, PROFILE_INSTRUCTIONS["concise"])
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        input_length = inputs["input_ids"].shape[1]
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=min(max(1, max_new_tokens), CONFIG["max_new_tokens"]),
            do_sample=temperature > 0,
            temperature=max(temperature, 0.01),
            top_p=0.9,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        def generate():
            try:
                return self.model.generate(**generation_kwargs)
            except Exception:
                streamer.end()
                raise

        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(None, generate)
        accumulated = ""
        try:
            async for token in self._stream_async(streamer):
                accumulated += token
                yield {"type": "token", "text": token}
            result = await asyncio.shield(future)
        finally:
            if not future.done():
                await asyncio.shield(future)
        eos = self.eos_reached(input_length, result)
        kl = None
        kl_error = None
        try:
            kl = await asyncio.to_thread(self.estimate_kl, result, input_length, adapter_name)
        except Exception as exc:
            logger.exception("KL hesaplanamadı")
            kl_error = str(exc)
        yield {
            "type": "done",
            "text": accumulated,
            "tokens": result.shape[1] - input_length,
            "eos": eos,
            "kl_mean": kl,
            "kl_error": kl_error,
            "adapter": adapter_name,
            "profile": profile,
            "telemetry": self.status(),
        }

    async def _stream_async(self, streamer):
        while True:
            token = await asyncio.to_thread(next, streamer, None)
            if token is None:
                break
            yield token


model_engine = ModelEngine()
