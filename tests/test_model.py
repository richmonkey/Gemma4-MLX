import math
import unittest

import mlx.core as mx
from mlx.utils import tree_flatten

from gemma4_mlx.model.gemma4 import Gemma4Model


def tiny_config():
    return {
        "vocab_size": 4,
        "vocab_size_per_layer_input": 4,
        "hidden_size": 2,
        "hidden_size_per_layer_input": 2,
        "intermediate_size": 2,
        "hidden_activation": "gelu_pytorch_tanh",
        "num_hidden_layers": 1,
        "num_kv_shared_layers": 0,
        "use_double_wide_mlp": True,
        "tie_word_embeddings": True,
        "final_logit_softcapping": 2.0,
        "layer_types": ["sliding_attention"],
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


class Gemma4ModelTests(unittest.TestCase):
    def test_tied_embedding_final_norm_and_softcapping(self):
        model = Gemma4Model(tiny_config())
        rows = [[1.0, -0.5], [2.0, 1.0], [-3.0, 0.5], [0.5, -3.0]]
        scale = [0.5, 1.5]
        model.embed_tokens.weight = mx.array(rows)
        model.norm.weight = mx.array(scale)

        layer = model.layers[0]
        layer.self_attn.o_proj.weight = mx.zeros_like(layer.self_attn.o_proj.weight)
        layer.mlp.down_proj.weight = mx.zeros_like(layer.mlp.down_proj.weight)
        layer.ple.per_layer_projection.weight = mx.zeros_like(layer.ple.per_layer_projection.weight)
        names = {name for name, _ in tree_flatten(model.parameters())}
        self.assertIn("embed_tokens.weight", names)
        self.assertFalse(any(name.startswith("lm_head.") for name in names))

        ids = [[1, 2], [0, 3]]
        expected_raw = []
        for batch in ids:
            sequence = []
            for token in batch:
                x = [v * math.sqrt(2) for v in rows[token]]
                rms = math.sqrt(sum(v**2 for v in x) / 2 + 0.25)
                normalized = [v * w / rms for v, w in zip(x, scale, strict=True)]
                sequence.append([sum(v * w for v, w in zip(normalized, row, strict=True)) for row in rows])
            expected_raw.append(sequence)

        tokens = mx.array(ids)
        actual = model(tokens)
        expected = 2 * mx.tanh(mx.array(expected_raw) / 2)
        self.assertEqual(actual.shape, (2, 2, 4))
        self.assertEqual(actual.dtype, mx.float32)
        self.assertTrue(mx.allclose(actual, expected, atol=1e-6).item())
        self.assertTrue(mx.all(mx.abs(actual) <= 2).item())
        self.assertTrue(mx.allclose(model(tokens, logits_to_keep=1), actual[:, -1:], atol=1e-6).item())

        model.final_logit_softcapping = None
        self.assertTrue(mx.allclose(model(tokens), mx.array(expected_raw), atol=1e-6).item())

    def test_routes_ple_and_reuses_the_last_nonshared_kv_per_attention_type(self):
        local, full = "sliding_attention", "full_attention"
        config = tiny_config()
        config.update(
            layer_types=[local, full, local, local, full],
            num_hidden_layers=5,
            num_kv_shared_layers=2,
        )
        model = Gemma4Model(config)
        ids = mx.array([[1, 0, 3]])
        offset = 4

        for layer in model.layers[3:]:
            layer.self_attn.v_proj.weight = mx.zeros_like(layer.self_attn.v_proj.weight)

        hidden = model.embed_tokens(ids) * math.sqrt(2)
        ple = model.ple(ids, hidden)
        hidden = model.layers[0](hidden, ple[..., 0, :], offset=offset)
        full_kv = model.layers[1].project_kv(hidden, offset=offset)
        hidden = model.layers[1](hidden, ple[..., 1, :], offset=offset, key_values=full_kv)
        local_kv = model.layers[2].project_kv(hidden, offset=offset)
        hidden = model.layers[2](hidden, ple[..., 2, :], offset=offset, key_values=local_kv)
        hidden = model.layers[3](hidden, ple[..., 3, :], offset=offset, key_values=local_kv)
        hidden = model.layers[4](hidden, ple[..., 4, :], offset=offset, key_values=full_kv)
        expected = 2 * mx.tanh((model.norm(hidden) @ model.embed_tokens.weight.T) / 2)

        self.assertTrue(mx.allclose(model(ids, offset=offset), expected, atol=1e-6).item())
        mx.eval(model(mx.array([[2, 1]])))
        self.assertTrue(mx.allclose(model(ids, offset=offset), expected, atol=1e-6).item())

    def test_rejects_invalid_ids_shape_and_missing_source(self):
        model = Gemma4Model(tiny_config())
        for ids in (mx.array([1, 2]), mx.zeros((1, 0), dtype=mx.int32), mx.zeros((1, 2))):
            with self.subTest(shape=ids.shape, dtype=ids.dtype), self.assertRaises(ValueError):
                model(ids)

        config = tiny_config()
        config.update(
            layer_types=["sliding_attention", "full_attention"],
            num_hidden_layers=2,
            num_kv_shared_layers=1,
        )
        with self.assertRaisesRegex(ValueError, "No non-shared K/V source"):
            Gemma4Model(config)
