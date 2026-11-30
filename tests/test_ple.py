import math
import unittest

import mlx.core as mx

from gemma4_mlx.model.ple import Gemma4PLE, Gemma4PLELayer


def tiny_config():
    return {
        "hidden_size": 3,
        "hidden_size_per_layer_input": 2,
        "num_hidden_layers": 2,
        "vocab_size_per_layer_input": 3,
        "rms_norm_eps": 0.25,
        "hidden_activation": "gelu_pytorch_tanh",
    }


def matvec(weights, x):
    return [sum(w * value for w, value in zip(row, x, strict=True)) for row in weights]


def rmsnorm(x, weights, eps):
    rms = math.sqrt(sum(value**2 for value in x) / len(x) + eps)
    return [value / rms * weight for value, weight in zip(x, weights, strict=True)]


class PLETests(unittest.TestCase):
    def assert_output(self, actual, expected, dtype, *, atol):
        expected = mx.array(expected, dtype=mx.float32)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, dtype)
        self.assertTrue(mx.allclose(actual.astype(mx.float32), expected, atol=atol).item())

    def test_model_side_scales_and_normalizes_each_layer_separately(self):
        embeddings = [[1, -1, 0, 2], [0, 2, -1, 0], [2, 0, 1, -1]]
        projection = [[2, 0, 1], [0, -1, 1], [0, 3, 0], [-1, 0, 1]]
        norm = [0.5, 1.5]
        input_ids = [[2, 0], [1, 2]]
        inputs = [[[1, 2, 0], [0, 1, -1]], [[1, -1, 0], [0, 0, 0]]]
        expected = []
        for ids, batch in zip(input_ids, inputs, strict=True):
            sequence = []
            for token, x in zip(ids, batch, strict=True):
                projected = [value / math.sqrt(3) for value in matvec(projection, x)]
                layers = []
                for start in (0, 2):
                    normalized = rmsnorm(projected[start : start + 2], norm, 0.25)
                    layers.append([
                        (normalized[i] + math.sqrt(2) * embeddings[token][start + i]) / math.sqrt(2)
                        for i in range(2)
                    ])
                sequence.append(layers)
            expected.append(sequence)

        for dtype, atol in ((mx.float32, 1e-6), (mx.bfloat16, 0.02)):
            with self.subTest(dtype=dtype):
                layer = Gemma4PLE(tiny_config())
                layer.load_weights([
                    ("embed_tokens_per_layer.weight", mx.array(embeddings, dtype=dtype)),
                    ("per_layer_model_projection.weight", mx.array(projection, dtype=dtype)),
                    ("per_layer_projection_norm.weight", mx.array(norm, dtype=dtype)),
                ], strict=True)
                actual = layer(mx.array(input_ids), mx.array(inputs, dtype=dtype))
                self.assert_output(actual, expected, dtype, atol=atol)

    def test_decoder_side_gate_projection_norm_and_residual(self):
        gate = [[1, 0, -1], [0, -1, 1]]
        projection = [[0.5, 0], [1, -1], [0, -0.5]]
        norm = [0.5, 2, 1]
        inputs = [[1, -2, 0.5], [-1, 1, 0], [1, 0, -1]]
        per_layer = [[2, -1], [-0.5, 1], [0, 0]]
        expected = []
        for x, ple in zip(inputs, per_layer, strict=True):
            gated = [
                value * 0.5 * g
                * (1 + math.tanh(math.sqrt(2 / math.pi) * (g + 0.044715 * g**3)))
                for g, value in zip(matvec(gate, x), ple, strict=True)
            ]
            residual = rmsnorm(matvec(projection, gated), norm, 0.25)
            expected.append([a + b for a, b in zip(x, residual, strict=True)])

        for dtype, atol in ((mx.float32, 1e-6), (mx.bfloat16, 0.02)):
            with self.subTest(dtype=dtype):
                layer = Gemma4PLELayer(tiny_config())
                layer.load_weights([
                    ("per_layer_input_gate.weight", mx.array(gate, dtype=dtype)),
                    ("per_layer_projection.weight", mx.array(projection, dtype=dtype)),
                    ("post_per_layer_input_norm.weight", mx.array(norm, dtype=dtype)),
                ], strict=True)
                x = mx.array([inputs], dtype=dtype)
                actual = layer(x, mx.array([per_layer], dtype=dtype))
                self.assert_output(actual, [expected], dtype, atol=atol)
                self.assertTrue(mx.array_equal(actual[0, -1], x[0, -1]).item())

    def test_rejects_misaligned_tokens_and_layer_vectors(self):
        config = tiny_config()
        with self.assertRaisesRegex(ValueError, "same token axes"):
            Gemma4PLE(config)(mx.zeros((2, 3), dtype=mx.int32), mx.zeros((2, 1, 3)))
        with self.assertRaisesRegex(ValueError, "match the hidden states"):
            Gemma4PLELayer(config)(mx.zeros((2, 3, 3)), mx.zeros((2, 1, 2)))
