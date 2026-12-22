import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from pydantic import ValidationError

from app import CompareRequest, compare
from src.config import ADAPTER_NAMES, discover_adapters
from src.model_engine import ModelEngine

A = "Model_IFD-DPO"
B = "Model_GP-GRPO"


async def events(response):
    return [
        json.loads(chunk.removeprefix("data: ").strip())
        async for chunk in response.body_iterator
    ]


class CompareTests(unittest.IsolatedAsyncioTestCase):
    async def test_comparison_streams_both_models_in_order(self):
        async def generate_stream(prompt, adapter_name):
            yield {"type": "token", "text": adapter_name}
            yield {"type": "done", "tokens": 1}

        with patch("app.model_engine.generate_stream", generate_stream):
            response = await compare(CompareRequest(prompt="test", model_a=A, model_b=B))
            result = await events(response)

        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(result[0], {"type": "start", "seed": 42})
        self.assertEqual(
            [(event["type"], event.get("side")) for event in result[1:]],
            [("side", "A"), ("token", "A"), ("done", "A"),
             ("side", "B"), ("token", "B"), ("done", "B")],
        )

    async def test_failure_is_assigned_to_side_and_stops_comparison(self):
        async def generate_stream(prompt, adapter_name):
            if adapter_name == B:
                raise RuntimeError("model error")
            yield {"type": "done"}

        with patch("app.model_engine.generate_stream", generate_stream):
            with self.assertLogs("app", level="ERROR"):
                result = await events(await compare(CompareRequest(prompt="test", model_a=A, model_b=B)))
        self.assertEqual(result[-1]["type"], "error")
        self.assertEqual(result[-1]["side"], "B")
        self.assertIn("model error", result[-1]["message"])

    async def test_generation_failure_does_not_leave_stream_waiting(self):
        class Inputs(dict):
            def to(self, device):
                return self

        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 2

            def __call__(self, *args, **kwargs):
                return Inputs(input_ids=torch.tensor([[1]]))

        class FailingModel:
            device = torch.device("cpu")

            def generate(self, **kwargs):
                raise RuntimeError("generation failed")

        engine = ModelEngine()
        engine.tokenizer = Tokenizer()
        engine.model = FailingModel()
        with patch.object(engine, "ensure_adapter"), patch("src.model_engine.torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                await asyncio.wait_for(self.collect(engine.generate_stream("prompt", A)), timeout=3)

    async def test_generation_reports_real_tokens_eos_and_time(self):
        class Inputs(dict):
            def to(self, device):
                return self

        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 2

            def __call__(self, text, **kwargs):
                assert text == "### Instruction:\nprompt\n\n### Response:\n"
                return Inputs(input_ids=torch.tensor([[9]]))

            def decode(self, tokens, **kwargs):
                return "".join("hello " if token == 1 else "" for token in tokens)

        class Model:
            device = torch.device("cpu")

            def generate(self, streamer, **kwargs):
                streamer.put(torch.tensor([[9]]))
                streamer.put(torch.tensor([1]))
                streamer.put(torch.tensor([2]))
                streamer.end()
                return torch.tensor([[9, 1, 2]])

        engine = ModelEngine()
        engine.tokenizer = Tokenizer()
        engine.model = Model()
        with patch.object(engine, "ensure_adapter"), patch("src.model_engine.torch.cuda.is_available", return_value=False):
            result = await asyncio.wait_for(self.collect(engine.generate_stream("prompt", A)), timeout=3)
        done = result[-1]
        self.assertEqual(done["tokens"], 2)
        self.assertTrue(done["eos"])
        self.assertGreater(done["seconds"], 0)
        self.assertAlmostEqual(done["tokens_per_second"], 2 / done["seconds"])
        self.assertIn("hello", "".join(item.get("text", "") for item in result))

    async def test_cancelling_generation_stops_worker(self):
        started = threading.Event()
        stopped = threading.Event()

        class Inputs(dict):
            def to(self, device):
                return self

        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 2

            def __call__(self, *args, **kwargs):
                return Inputs(input_ids=torch.tensor([[9]]))

        class Model:
            device = torch.device("cpu")

            def generate(self, streamer, stopping_criteria, **kwargs):
                started.set()
                try:
                    while not stopping_criteria(torch.tensor([[9]]), None).all().item():
                        time.sleep(0.01)
                    streamer.end()
                    return torch.tensor([[9]])
                finally:
                    stopped.set()

        engine = ModelEngine()
        engine.tokenizer = Tokenizer()
        engine.model = Model()
        with patch.object(engine, "ensure_adapter"), patch("src.model_engine.torch.cuda.is_available", return_value=False):
            task = asyncio.create_task(self.collect(engine.generate_stream("prompt", A)))
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3)
            self.assertTrue(stopped.is_set())

    @staticmethod
    async def collect(iterator):
        return [item async for item in iterator]


class ConfigurationTests(unittest.TestCase):
    def test_only_six_alignment_models_are_accepted(self):
        self.assertEqual(len(ADAPTER_NAMES), 6)
        CompareRequest(prompt="test", model_a=A, model_b=A)
        with self.assertRaises(ValidationError):
            CompareRequest(prompt="test", model_a="Model_SFT-IFD1k", model_b=B)
        with self.assertRaises(ValidationError):
            CompareRequest(prompt="   ", model_a=A, model_b=B)

    def test_discovers_alingment_and_requires_both_adapter_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "checkpoints" / "alingment" / A / "adapter"
            path.mkdir(parents=True)
            (path / "adapter_config.json").write_text("{}", encoding="utf-8")
            with patch("src.config.BASE_DIR", root):
                self.assertIsNone(discover_adapters()[A])
                (path / "adapter_model.safetensors").touch()
                self.assertEqual(discover_adapters()[A], str(path.resolve()))
                self.assertIsNone(discover_adapters()[B])


if __name__ == "__main__":
    unittest.main()
