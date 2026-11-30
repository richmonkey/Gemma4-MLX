import json
import math
import unittest
from pathlib import Path

import mlx.core as mx

from gemma4_mlx.model.layers import Embedding, Linear, PartialRoPE, RMSNorm, RoPE


CONFIG_PATH = Path(__file__).resolve().parents[1] / "gemma-4-E2B-it" / "config.json"


def rotate_reference(vector, position, base, rotated_pairs):
    result = vector.copy()
    half = len(vector) // 2
    for index in range(rotated_pairs):
        angle = position / base ** (2 * index / len(vector))
        cosine, sine = math.cos(angle), math.sin(angle)
        first, second = vector[index], vector[index + half]
        result[index] = first * cosine - second * sine
        result[index + half] = second * cosine + first * sine
    return result


class BaseLayerTests(unittest.TestCase):
    def assert_array_close(self, actual, expected, dtype, *, atol=1e-6):
        expected = mx.array(expected, dtype=mx.float32)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, dtype)
        self.assertTrue(mx.allclose(actual.astype(mx.float32), expected, atol=atol).item())

    def test_linear_bf16_with_checkpoint_weight_layout(self):
        layer = Linear(3, 2, bias=False)
        layer.load_weights([("weight", mx.array([[2, -1, 1], [0, 3, 2]], dtype=mx.bfloat16))])
        x = mx.array([[[1, 2, 3], [-1, 0, 4]]], dtype=mx.bfloat16)
        self.assert_array_close(layer(x), [[[3, 12], [2, 8]]], mx.bfloat16)
        self.assertEqual(set(layer.parameters()), {"weight"})

    def test_linear_bias(self):
        layer = Linear(2, 1)
        layer.load_weights([("weight", mx.array([[2.0, 3.0]])), ("bias", mx.array([-1.0]))])
        self.assert_array_close(layer(mx.array([[1.0, 2.0]])), [[7.0]], mx.float32)

    def test_embedding_and_tied_output_projection(self):
        layer = Embedding(3, 2)
        layer.load_weights([("weight", mx.array([[1, 2], [3, -1], [4, 5]], dtype=mx.bfloat16))])
        x = layer(mx.array([[2, 0], [1, 2]], dtype=mx.int32))
        self.assert_array_close(x, [[[4, 5], [1, 2]], [[3, -1], [4, 5]]], mx.bfloat16)
        self.assert_array_close(layer.as_linear(x[0, 1]), [5, 1, 14], mx.bfloat16)
        self.assertEqual(set(layer.parameters()), {"weight"})

    def test_scaled_rms_norm_uses_direct_checkpoint_scale(self):
        layer = RMSNorm(2)
        layer.load_weights([("weight", mx.array([2.0, 0.5], dtype=mx.bfloat16))])
        x = mx.array([[[3, 4], [0, 0]]], dtype=mx.bfloat16)
        rms = math.sqrt((3**2 + 4**2) / 2 + 1e-6)
        self.assert_array_close(layer(x), [[[6 / rms, 2 / rms], [0, 0]]], mx.bfloat16, atol=0.005)
        self.assertEqual(set(layer.parameters()), {"weight"})

    def test_unscaled_rms_norm_has_no_parameters_and_accumulates_in_float32(self):
        layer = RMSNorm(2, with_scale=False)
        for dtype, atol in ((mx.float32, 1e-6), (mx.float16, 0.001), (mx.bfloat16, 0.005)):
            with self.subTest(dtype=dtype):
                x = mx.array([[[1024, -512], [0, 0]]], dtype=dtype)
                rms = math.sqrt((1024**2 + 512**2) / 2 + 1e-6)
                expected = [[[1024 / rms, -512 / rms], [0, 0]]]
                self.assert_array_close(layer(x), expected, dtype, atol=atol)
        self.assertEqual(layer.parameters(), {})

    def test_rope_matches_split_half_reference_with_offset(self):
        vectors = [[1.0, 2.0, 3.0, 4.0], [-2.0, 0.5, 1.0, 3.0]]
        x = mx.array([[vectors]], dtype=mx.float32)
        layer = RoPE(4, base=100.0)
        expected = [
            rotate_reference(vector, position, 100.0, 2)
            for position, vector in enumerate(vectors, start=7)
        ]
        self.assert_array_close(layer(x, offset=7), [[expected]], mx.float32)
        self.assert_array_close(layer(x[..., :1, :]), [[vectors[:1]]], mx.float32)

    def test_checkpoint_partial_rope_uses_full_head_pairing_and_wavelengths(self):
        config = json.loads(CONFIG_PATH.read_text())["text_config"]
        dim = config["global_head_dim"]
        params = config["rope_parameters"]["full_attention"]
        factor, base = params["partial_rotary_factor"], params["rope_theta"]
        active_pairs = int(dim // 2 * factor)
        layer = PartialRoPE(dim, factor, base=base)
        vector = [(((i * 7) % 29) - 14) / 16 for i in range(dim)]
        expected = [[rotate_reference(vector, 11, base, active_pairs)]]
        for dtype, atol in ((mx.float32, 1e-6), (mx.bfloat16, 0.005)):
            with self.subTest(dtype=dtype):
                x = mx.array([[vector]], dtype=dtype)
                y = layer(x, offset=11)
                self.assert_array_close(y, expected, dtype, atol=atol)
                for unchanged in (slice(active_pairs, dim // 2), slice(dim // 2 + active_pairs, dim)):
                    self.assertTrue(mx.array_equal(y[..., unchanged], x[..., unchanged]).item())
        self.assertEqual(layer.parameters(), {})

    def test_partial_rope_endpoints_and_prefill_decode_consistency(self):
        x = mx.arange(24, dtype=mx.float32).reshape(1, 3, 8)
        self.assertTrue(mx.array_equal(PartialRoPE(8, 0, base=100.0)(x, offset=4), x).item())
        full = PartialRoPE(8, 1, base=100.0)
        self.assertTrue(mx.allclose(full(x, offset=4), RoPE(8, base=100.0)(x, offset=4)).item())
        partial = PartialRoPE(8, 0.5, base=100.0)
        offset = 131_069
        prefill = partial(x, offset=offset)
        decode = partial(x[..., -1:, :], offset=offset + 2)
        self.assertTrue(mx.array_equal(prefill[..., -1:, :], decode).item())
