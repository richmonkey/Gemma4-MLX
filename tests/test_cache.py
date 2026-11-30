import json
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

from gemma4_mlx.model.decoder import Gemma4DecoderLayer
from gemma4_mlx.model.gemma4 import Gemma4Model


def small_model(*, window=2):
    config_path = Path(__file__).resolve().parents[1] / "gemma-4-E2B-it" / "config.json"
    config = json.loads(config_path.read_text())["text_config"]
    local, full = "sliding_attention", "full_attention"
    config.update(
        vocab_size=4,
        vocab_size_per_layer_input=4,
        hidden_size=4,
        hidden_size_per_layer_input=2,
        intermediate_size=4,
        num_hidden_layers=5,
        num_kv_shared_layers=2,
        layer_types=[local, full, local, local, full],
        head_dim=2,
        global_head_dim=4,
        num_attention_heads=2,
        max_position_embeddings=1024,
        sliding_window=window,
    )
    return Gemma4Model(config)


class KVCacheTests(unittest.TestCase):
    def assert_logits_close(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(mx.allclose(actual, expected, atol=3e-5, rtol=1e-4).item())

    def test_long_prefill_and_incremental_chunks_match_full_forward(self):
        model = small_model()
        ids = mx.array([[0, 1, 2, 3, 1, 0, 2, 1, 3], [2, 0, 3, 0, 1, 1, 0, 3, 1]])
        cache = model.make_cache()
        reference = model(ids)
        self.assertEqual(cache.position, 0)
        self.assertEqual(cache.layer_lengths, {})
        start = 0
        for end in (4, 5, 8, 9):
            with self.subTest(start=start, end=end):
                actual = model(ids[:, start:end], cache=cache)
                self.assert_logits_close(actual, reference[:, start:end])
                self.assertEqual(cache.position, end)
                self.assertEqual(cache.layer_lengths, {0: 2, 1: end, 2: 2})
            start = end

    def test_global_capacity_growth_and_single_token_local_window(self):
        model = small_model(window=1)
        ids = (mx.arange(259) % 4)[None, :]
        cache = model.make_cache()
        model(ids[:, :256], cache=cache, logits_to_keep=1)
        for end in (257, 259):
            start = cache.position
            actual = model(ids[:, start:end], cache=cache)
            self.assert_logits_close(actual, model(ids[:, :end])[:, start:])
            self.assertEqual(cache.layer_lengths, {0: 1, 1: end, 2: 1})

    def test_independent_calls_clear_and_reuse_cache(self):
        model = small_model()
        first, second = model.make_cache(), model.make_cache()
        prompt_a, prompt_b = mx.array([[0, 1, 3]]), mx.array([[2, 0]])
        token = mx.array([[1]])
        model(prompt_a, cache=first)
        model(prompt_b, cache=second)
        actual = model(token, cache=first)
        self.assert_logits_close(actual, model(mx.concatenate((prompt_a, token), axis=1))[:, -1:])
        self.assertEqual(second.position, 2)
        first.clear()
        self.assertEqual(first.position, 0)
        self.assertEqual(first.layer_lengths, {})
        self.assert_logits_close(model(prompt_b, cache=first), model(prompt_b))

    def test_failed_or_incompatible_update_preserves_previous_state(self):
        model = small_model()
        cache = model.make_cache()
        prompt, token = mx.array([[1, 2, 3]]), mx.array([[0]])
        model(prompt, cache=cache)
        call = Gemma4DecoderLayer.__call__

        def fail_after_first_layer(layer, *args, **kwargs):
            if layer is model.layers[1]:
                raise RuntimeError("injected layer failure")
            return call(layer, *args, **kwargs)

        with patch.object(Gemma4DecoderLayer, "__call__", fail_after_first_layer):
            with self.assertRaisesRegex(RuntimeError, "layer failure"):
                model(token, cache=cache)
        with self.assertRaisesRegex(ValueError, "Batch size changed"):
            model(mx.array([[0], [1]]), cache=cache)
        with self.assertRaisesRegex(ValueError, "different model"):
            small_model()(token, cache=cache)
        with self.assertRaisesRegex(ValueError, "managed automatically"):
            model(token, cache=cache, offset=99)
        self.assertEqual(cache.position, 3)
        self.assertEqual(cache.layer_lengths, {0: 2, 1: 3, 2: 2})
        self.assert_logits_close(model(token, cache=cache), model(mx.array([[1, 2, 3, 0]]))[:, -1:])
