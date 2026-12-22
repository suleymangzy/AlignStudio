import asyncio
import json
import unittest
from unittest.mock import patch

import torch

from app import GenerateRequest, compare
from src.model_engine import ModelEngine


async def events(response):
    return [
        json.loads(chunk.removeprefix("data: ").strip())
        async for chunk in response.body_iterator
    ]


class CompareTests(unittest.IsolatedAsyncioTestCase):
    async def test_comparison_streams_both_models_in_order(self):
        async def generate_stream(**kwargs):
            yield {"type": "token", "text": kwargs["adapter_name"]}
            yield {"type": "done"}

        with patch("app.model_engine.generate_stream", generate_stream):
            result = await events(await compare(GenerateRequest(
                prompt="test", model_a="first", model_b="second", seed=7
            )))

        self.assertEqual(result[0], {"type": "start", "seed": 7})
        self.assertEqual(
            [(event["type"], event.get("side")) for event in result[1:]],
            [("side", "A"), ("token", "A"), ("done", "A"),
             ("side", "B"), ("token", "B"), ("done", "B")],
        )

    async def test_failure_is_assigned_to_the_right_side(self):
        async def generate_stream(**kwargs):
            if kwargs["adapter_name"] == "second":
                raise RuntimeError("model error")
            yield {"type": "done"}

        with patch("app.model_engine.generate_stream", generate_stream):
            result = await events(await compare(GenerateRequest(
                prompt="test", model_a="first", model_b="second"
            )))
        self.assertEqual(result[-1], {"type": "error", "side": "B", "message": "model error"})

    async def test_stream_iteration_finishes_on_stop_iteration(self):
        engine = ModelEngine()
        result = await asyncio.wait_for(
            self._collect(engine._stream_async(iter(["first", "last"]))), timeout=2
        )
        self.assertEqual(result, ["first", "last"])

    async def test_generation_failure_does_not_leave_stream_waiting(self):
        class Inputs(dict):
            def to(self, device):
                return self

        class Tokenizer:
            eos_token_id = 2

            def apply_chat_template(self, *args, **kwargs):
                return "prompt"

            def __call__(self, *args, **kwargs):
                return Inputs(input_ids=torch.tensor([[1]]))

        class FailingModel:
            device = torch.device("cpu")

            def set_adapter(self, name):
                pass

            def generate(self, **kwargs):
                raise RuntimeError("generation failed")

        engine = ModelEngine()
        engine.loaded = True
        engine.loaded_adapters.add("test")
        engine.tokenizer = Tokenizer()
        engine.model = FailingModel()
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            await asyncio.wait_for(
                self._collect(engine.generate_stream("prompt", "test")), timeout=2
            )

    def test_kl_uses_sft_reference_and_restores_adapter(self):
        class Output:
            def __init__(self, logits):
                self.logits = logits

        class Model:
            active = "Model_GP-DPO"

            def set_adapter(self, name):
                self.active = name

            def __call__(self, input_ids):
                values = [1.0, 0.0] if self.active == "Model_GP-DPO" else [0.0, 1.0]
                return Output(torch.tensor([[values] * input_ids.shape[1]]))

        engine = ModelEngine()
        engine.model = Model()
        engine.loaded_adapters = {"Model_SFT-GP-Strat1k", "Model_GP-DPO"}
        kl = engine.estimate_kl(torch.tensor([[1, 2, 3]]), 1, "Model_GP-DPO")
        self.assertAlmostEqual(kl, 0.462117, places=5)
        self.assertEqual(engine.model.active, "Model_GP-DPO")
        self.assertEqual(engine.estimate_kl(torch.tensor([[1, 2]]), 1, "Model_SFT-GP-Strat1k"), 0.0)

    @staticmethod
    async def _collect(iterator):
        return [item async for item in iterator]


if __name__ == "__main__":
    unittest.main()
