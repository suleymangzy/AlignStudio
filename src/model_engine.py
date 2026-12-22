import asyncio
import random
import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)
from peft import PeftModel

from src.config import CONFIG, discover_adapters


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

    def estimate_kl(self, token_ids, input_length):
        if self.model is None:
            return None
        try:
            gen_length = token_ids.shape[1] - input_length
            if gen_length <= 0:
                return None
            with torch.no_grad():
                adapted_logits = self.model(input_ids=token_ids).logits
                with self.model.disable_adapter():
                    reference_logits = self.model(input_ids=token_ids).logits

            start = input_length - 1
            end = token_ids.shape[1] - 1
            if end <= start:
                return None
            adapted = adapted_logits[0, start:end].float()
            reference = reference_logits[0, start:end].float()
            log_p = torch.log_softmax(adapted, dim=-1)
            log_q = torch.log_softmax(reference, dim=-1)
            target = token_ids[0, input_length:]
            if target.shape[0] != adapted.shape[0]:
                target = target[: adapted.shape[0]]
            kl = (torch.exp(log_p) * (log_p - log_q)).sum(dim=-1)
            return float(kl.mean().cpu().item())
        except Exception:
            return None

    async def generate_stream(
        self, prompt, adapter_name, profile="concise",
        max_new_tokens=512, temperature=0.7, seed=42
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

        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(None, lambda: self.model.generate(**generation_kwargs))
        accumulated = ""
        async for token in self._stream_async(streamer):
            accumulated += token
            yield {"type": "token", "text": token}

        result = await future
        eos = self.eos_reached(input_length, result)
        kl = self.estimate_kl(result, input_length)
        trimmed = len(accumulated.strip())
        yield {
            "type": "done",
            "text": accumulated,
            "tokens": trimmed,
            "eos": eos,
            "kl_mean": kl,
            "adapter": adapter_name,
            "profile": profile,
            "telemetry": self.status(),
        }

    async def _stream_async(self, streamer):
        while True:
            try:
                token = await asyncio.to_thread(next, streamer)
            except StopIteration:
                break
            if token is None:
                break
            yield token


model_engine = ModelEngine()
