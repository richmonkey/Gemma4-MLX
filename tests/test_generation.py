import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx

from gemma4_mlx import GemmaModel, GemmaTokenizer, apply_chat_template
from gemma4_mlx.generation import decode, generate_tokens, prefill
from gemma4_mlx.sampling import SamplingConfig


MODEL_DIR = Path(__file__).resolve().parents[1] / "gemma-4-E2B-it"


class ScriptedModel:
    """Return a chosen token per forward position while recording cache usage."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.caches = []
        self.calls = []

    def make_cache(self):
        cache = SimpleNamespace(position=0, step=0)
        self.caches.append(cache)
        return cache

    def __call__(self, ids, *, cache, logits_to_keep):
        self.calls.append((ids.tolist()[0], cache.position, logits_to_keep))
        token = self.tokens[cache.step]
        cache.step += 1
        cache.position += ids.shape[1]
        scores = mx.where(mx.arange(max(self.tokens) + 1) == token, 10.0, -10.0)
        return scores[None, None, :]


class SamplingTests(unittest.TestCase):
    def test_greedy_is_deterministic_and_top_k_one_chooses_the_maximum(self):
        logits = mx.array([1.0, -1.0, 3.0, 2.0], dtype=mx.bfloat16)
        for config in (SamplingConfig(), SamplingConfig(temperature=2.0, top_k=1)):
            for seed in (1, 53):
                self.assertEqual(config.sample(logits, key=mx.random.key(seed)).item(), 2)

    def test_temperature_and_top_p_include_threshold_crossing_token(self):
        logits = mx.array([2 * math.log(p) for p in (0.15, 0.1, 0.5, 0.25)])
        sampling = SamplingConfig(temperature=2.0, top_k=3, top_p=0.7)
        key = mx.random.key(5)
        with patch("mlx.core.random.categorical", return_value=mx.array(1)) as categorical:
            self.assertEqual(sampling.sample(logits, key=key).item(), 3)
        scores = categorical.call_args.args[0].tolist()
        self.assertAlmostEqual(scores[0], 0, places=6)
        self.assertAlmostEqual(scores[1], math.log(0.5), places=6)
        self.assertEqual(scores[2], -math.inf)
        self.assertIs(categorical.call_args.kwargs["key"], key)

    def test_unfiltered_sampling_is_reproducible_with_a_key(self):
        sampling = SamplingConfig(temperature=1.0)
        logits = mx.array([0.4, 0.3, 0.2, 0.1])
        first = sampling.sample(logits, key=mx.random.key(7)).item()
        self.assertEqual(first, sampling.sample(logits, key=mx.random.key(7)).item())

    def test_invalid_sampling_options(self):
        for options in (
            {"temperature": -1}, {"temperature": math.nan},
            {"top_k": -1}, {"top_k": 1.5}, {"top_p": 0}, {"top_p": 1.1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SamplingConfig(**options)


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = GemmaTokenizer(MODEL_DIR)
        cls.generation_config = json.loads((MODEL_DIR / "generation_config.json").read_text())

    def test_prefill_and_decode_move_the_same_cache(self):
        model = ScriptedModel([4, 2])
        with self.assertRaisesRegex(ValueError, "populated prompt"):
            decode(model, 4, model.make_cache())
        logits, cache = prefill(model, mx.array([[2, 8, 9]]))
        self.assertEqual(mx.argmax(logits).item(), 4)
        self.assertEqual(cache.position, 3)
        self.assertEqual(mx.argmax(decode(model, 4, cache)).item(), 2)
        self.assertEqual(model.calls, [([2, 8, 9], 0, 1), ([4], 3, 1)])
        self.assertEqual(cache.position, 4)

    def test_max_new_tokens_and_no_unnecessary_decode(self):
        model = ScriptedModel([7, 8, 9])
        prompt = mx.array([[2, 3]])
        self.assertEqual(list(generate_tokens(model, prompt, max_new_tokens=0)), [])
        self.assertEqual(model.calls, [])
        with self.assertRaisesRegex(ValueError, "max_new_tokens"):
            list(generate_tokens(model, prompt, max_new_tokens=-1))
        self.assertEqual(list(generate_tokens(model, prompt, max_new_tokens=2)), [7, 8])
        self.assertEqual(model.calls, [([2, 3], 0, 1), ([7], 2, 1)])

    def test_all_checkpoint_stop_ids_are_excluded_from_output(self):
        completion = self.tokenizer.encode("你好！")
        for stop in (1, 106, 50):
            with self.subTest(stop=stop):
                model = ScriptedModel([*completion, stop, *completion])
                runtime = GemmaModel(model, self.tokenizer, self.generation_config)
                self.assertEqual(runtime.stop_token_ids, {1, 106, 50})
                self.assertEqual(
                    runtime.generate("Prompt", temperature=0, max_new_tokens=20), "你好！"
                )
                self.assertEqual(len(model.calls), len(completion) + 1)
                self.assertTrue(all(len(ids) == 1 for ids, _, _ in model.calls[1:]))
                self.assertEqual(model.calls[0][0][0], 2)

    def test_streams_byte_fallback_and_keeps_chats_independent(self):
        completion = self.tokenizer.encode("𡉺！")
        model = ScriptedModel([*completion, 106])
        runtime = GemmaModel(model, self.tokenizer, {"do_sample": False})
        history = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！"},
            {"role": "user", "content": "请重复这个字：𡉺"},
        ]
        first = runtime.stream_chat(history)
        second = runtime.stream_chat([{"role": "user", "content": "另一个会话"}])
        self.assertEqual(next(first), "𡉺")
        self.assertEqual(next(second), "𡉺")
        self.assertEqual("".join(first), "！")
        self.assertEqual("".join(second), "！")
        self.assertIsNot(model.caches[0], model.caches[1])
        expected = self.tokenizer.encode(apply_chat_template(history, add_generation_prompt=True))
        self.assertEqual(model.calls[0], (expected, 0, 1))
        self.assertEqual(runtime.chat(history), "𡉺！")

    def test_seeded_sampling_is_repeatable_per_generation(self):
        class UniformModel(ScriptedModel):
            def __call__(self, ids, *, cache, logits_to_keep):
                return mx.zeros_like(super().__call__(ids, cache=cache, logits_to_keep=logits_to_keep))

        model = UniformModel([7, 7, 7])
        prompt = mx.array([[2, 3]])
        options = dict(max_new_tokens=3, sampling=SamplingConfig(temperature=1), seed=42)
        result = list(generate_tokens(model, prompt, **options))
        self.assertEqual(len(result), 3)
        self.assertEqual(list(generate_tokens(model, prompt, **options)), result)
