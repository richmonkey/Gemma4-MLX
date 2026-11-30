import math
import unittest

import mlx.core as mx
from mlx.utils import tree_flatten

from gemma4_mlx.model.mlp import Gemma4MLP


def tiny_config():
    return {
        "hidden_size": 2,
        "intermediate_size": 3,
        "num_hidden_layers": 4,
        "num_kv_shared_layers": 2,
        "use_double_wide_mlp": True,
        "hidden_activation": "gelu_pytorch_tanh",
    }


def reference_geglu(token, gate_weights, up_weights, down_weights):
    def dot(left, right):
        return sum(a * b for a, b in zip(left, right, strict=True))

    gated = []
    for gate_row, up_row in zip(gate_weights, up_weights, strict=True):
        gate = dot(token, gate_row)
        gelu = 0.5 * gate * (1 + math.tanh(math.sqrt(2 / math.pi) * (gate + 0.044715 * gate**3)))
        gated.append(gelu * dot(token, up_row))
    return [dot(gated, row) for row in down_weights]


class MLPTests(unittest.TestCase):
    def test_checkpoint_parameter_names_and_width_boundary(self):
        config = tiny_config()
        for index, width in enumerate((3, 3, 6, 6)):
            with self.subTest(index=index):
                layer = Gemma4MLP(config, index)
                parameters = dict(tree_flatten(layer.parameters()))
                self.assertEqual(layer.intermediate_size, width)
                self.assertEqual(
                    {name: value.shape for name, value in parameters.items()},
                    {
                        "gate_proj.weight": (width, 2),
                        "up_proj.weight": (width, 2),
                        "down_proj.weight": (2, width),
                    },
                )

    def test_double_wide_can_be_disabled(self):
        config = tiny_config()
        config["use_double_wide_mlp"] = False
        self.assertEqual(Gemma4MLP(config, 3).intermediate_size, 3)
        config["use_double_wide_mlp"] = True
        config["num_kv_shared_layers"] = 0
        self.assertEqual(Gemma4MLP(config, 3).intermediate_size, 3)

    def test_standard_and_double_wide_match_scalar_reference(self):
        tokens = [[1.0, 0.5], [-1.0, 1.5], [0.0, 0.0]]
        for index in (1, 2):
            for dtype, atol in ((mx.float32, 1e-6), (mx.bfloat16, 0.006)):
                with self.subTest(index=index, dtype=dtype):
                    layer = Gemma4MLP(tiny_config(), index)
                    width = layer.intermediate_size
                    gate = [[(i - 2) / 2, 0.75] for i in range(width)]
                    up = [[-0.25, (i + 1) / 4] for i in range(width)]
                    down = [[0.25] * width, [(-1) ** i * 0.5 for i in range(width)]]
                    layer.load_weights([
                        ("gate_proj.weight", mx.array(gate, dtype=dtype)),
                        ("up_proj.weight", mx.array(up, dtype=dtype)),
                        ("down_proj.weight", mx.array(down, dtype=dtype)),
                    ], strict=True)
                    x = mx.array([tokens, tokens[::-1]], dtype=dtype)
                    output = layer(x)
                    expected = mx.array([
                        [reference_geglu(token, gate, up, down) for token in batch]
                        for batch in (tokens, tokens[::-1])
                    ])
                    self.assertEqual(output.shape, x.shape)
                    self.assertEqual(output.dtype, dtype)
                    self.assertTrue(mx.allclose(output.astype(mx.float32), expected, atol=atol).item())

    def test_rejects_invalid_layer_index_and_unrecognized_activation(self):
        config = tiny_config()
        for index in (-1, 4):
            with self.subTest(index=index), self.assertRaises(IndexError):
                Gemma4MLP(config, index)
        config["hidden_activation"] = "silu"
        with self.assertRaisesRegex(ValueError, "silu"):
            Gemma4MLP(config, 0)
