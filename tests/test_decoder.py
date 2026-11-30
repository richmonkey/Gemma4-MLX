import math
import unittest

import mlx.core as mx

from gemma4_mlx.model.decoder import Gemma4DecoderLayer


def tiny_config():
    return {
        "hidden_size": 2,
        "hidden_size_per_layer_input": 2,
        "intermediate_size": 2,
        "hidden_activation": "gelu_pytorch_tanh",
        "num_hidden_layers": 2,
        "num_kv_shared_layers": 1,
        "use_double_wide_mlp": False,
        "layer_types": ["sliding_attention", "full_attention"],
        "head_dim": 2,
        "global_head_dim": 2,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "sliding_window": 2,
        "attention_bias": False,
        "rms_norm_eps": 0.25,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 100},
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 10000,
                "partial_rotary_factor": 1,
            },
        },
    }


class DecoderLayerTests(unittest.TestCase):
    def test_residual_norm_and_scalar_order_against_one_token_reference(self):
        weights = {
            "input_layernorm.weight": [0.5, 2],
            "self_attn.q_proj.weight": [[1, 0], [0, 1]],
            "self_attn.k_proj.weight": [[1, 0], [0, 1]],
            "self_attn.v_proj.weight": [[1, 0], [0, 0.5]],
            "self_attn.o_proj.weight": [[0, 2], [1, -0.5]],
            "self_attn.q_norm.weight": [1, 1],
            "self_attn.k_norm.weight": [1, 1],
            "post_attention_layernorm.weight": [0.5, 1.5],
            "pre_feedforward_layernorm.weight": [1.5, 0.5],
            "mlp.gate_proj.weight": [[1, -0.5], [0, 1]],
            "mlp.up_proj.weight": [[0, 0.5], [-1, 1]],
            "mlp.down_proj.weight": [[1, 0.25], [0.5, -1]],
            "post_feedforward_layernorm.weight": [0.75, 2],
            "ple.per_layer_input_gate.weight": [[0.5, 0], [1, -1]],
            "ple.per_layer_projection.weight": [[1, 0.5], [0, -1]],
            "ple.post_per_layer_input_norm.weight": [1.5, 0.5],
            "layer_scalar": [0.375],
        }
        x, per_layer_input = [1.5, -0.75], [0.5, 2]

        def norm(vector, scale):
            denominator = math.sqrt(sum(v * v for v in vector) / len(vector) + 0.25)
            return [v * w / denominator for v, w in zip(vector, scale, strict=True)]

        def project(name, vector):
            return [sum(w * v for w, v in zip(row, vector, strict=True)) for row in weights[name]]

        def gelu(value):
            angle = math.sqrt(2 / math.pi) * (value + 0.044715 * value**3)
            return 0.5 * value * (1 + math.tanh(angle))

        def residual(vector, delta, norm_name):
            return [a + b for a, b in zip(vector, norm(delta, weights[norm_name]), strict=True)]

        # With one token the only attention probability is 1.
        v = project("self_attn.v_proj.weight", norm(x, weights["input_layernorm.weight"]))
        attention = project("self_attn.o_proj.weight", norm(v, [1, 1]))
        after_attention = residual(x, attention, "post_attention_layernorm.weight")

        mlp_input = norm(after_attention, weights["pre_feedforward_layernorm.weight"])
        gate = project("mlp.gate_proj.weight", mlp_input)
        up = project("mlp.up_proj.weight", mlp_input)
        mlp = project("mlp.down_proj.weight", [gelu(g) * u for g, u in zip(gate, up, strict=True)])
        after_mlp = residual(after_attention, mlp, "post_feedforward_layernorm.weight")

        gate = project("ple.per_layer_input_gate.weight", after_mlp)
        ple = project(
            "ple.per_layer_projection.weight",
            [gelu(g) * p for g, p in zip(gate, per_layer_input, strict=True)],
        )
        after_ple = residual(after_mlp, ple, "ple.post_per_layer_input_norm.weight")
        expected = mx.array([[[v * weights["layer_scalar"][0] for v in after_ple]]])

        for dtype, atol in ((mx.float32, 1e-6), (mx.bfloat16, 0.02)):
            with self.subTest(dtype=dtype):
                layer = Gemma4DecoderLayer(tiny_config(), 0)
                layer.load_weights(
                    [(name, mx.array(values, dtype=dtype)) for name, values in weights.items()],
                    strict=True,
                )
                actual = layer(mx.array([[x]], dtype=dtype), mx.array([[per_layer_input]], dtype=dtype))
                self.assertEqual(actual.shape, (1, 1, 2))
                self.assertEqual(actual.dtype, dtype)
                self.assertTrue(mx.allclose(actual.astype(mx.float32), expected, atol=atol).item())
                self.assertIn("layer_scalar", layer.parameters())
                self.assertNotIn("layer_scalar", layer.trainable_parameters())

    def test_projected_kv_reuse_matches_full_forward_on_query_suffix(self):
        x = mx.array([[[1.0, -0.5], [0.75, 2.0], [-1.5, 1.0]]])
        ple = mx.array([[[0.5, 1.0], [-1.0, 0.5], [1.5, 0.25]]])
        for index in (0, 1):
            with self.subTest(index=index):
                layer = Gemma4DecoderLayer(tiny_config(), index)
                layer.input_layernorm.weight = mx.array([0.75, 1.5])
                kv = layer.project_kv(x, offset=7)
                expected_kv = layer.self_attn.project_kv(layer.input_layernorm(x), offset=7)
                for actual, expected in zip(kv, expected_kv, strict=True):
                    self.assertTrue(mx.array_equal(actual, expected).item())
                full = layer(x, ple, offset=7)
                suffix = layer(x[:, -1:], ple[:, -1:], offset=9, key_values=kv)
                self.assertTrue(mx.allclose(suffix, full[:, -1:], atol=1e-5).item())
