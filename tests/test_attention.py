import math
import unittest

import mlx.core as mx
from mlx.utils import tree_flatten

from gemma4_mlx.model.attention import Gemma4Attention


def tiny_config():
    return {
        "layer_types": ["sliding_attention", "full_attention"],
        "hidden_size": 6,
        "head_dim": 4,
        "global_head_dim": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "sliding_window": 2,
        "attention_bias": False,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 100},
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 10000,
                "partial_rotary_factor": 0.5,
            },
        },
    }


def load_example_weights(layer, dtype):
    weights = {}
    for index, (name, weight) in enumerate(sorted(tree_flatten(layer.parameters())), start=1):
        values = mx.arange(weight.size, dtype=mx.float32)
        values = (values * (index + 3) % 29 - 14) / 16
        if name.endswith("_norm.weight"):
            values = values + 1
        weights[name] = values.reshape(weight.shape).astype(dtype)
    layer.load_weights(list(weights.items()))
    return {name: array.astype(mx.float32).tolist() for name, array in weights.items()}


def dot(left, right):
    return sum(x * y for x, y in zip(left, right, strict=True))


def reference_attention(tokens, weights, config, *, local, offset):
    """Small scalar reference independent of MLX or the production attention path."""
    dim = config["head_dim"] if local else config["global_head_dim"]
    mode = "sliding_attention" if local else "full_attention"
    rope = config["rope_parameters"][mode]
    half = dim // 2
    rotated_pairs = int(half * rope.get("partial_rotary_factor", 1))
    heads_per_group = config["num_attention_heads"] // config["num_key_value_heads"]

    def project(token, name, position):
        flat = [dot(token, row) for row in weights[f"{name}_proj.weight"]]
        heads = []
        for start in range(0, len(flat), dim):
            head = flat[start : start + dim]
            divisor = math.sqrt(dot(head, head) / dim + config["rms_norm_eps"])
            head = [value / divisor for value in head]
            if name != "v":
                scale = weights[f"{name}_norm.weight"]
                head = [value * factor for value, factor in zip(head, scale, strict=True)]
                for i in range(rotated_pairs):
                    angle = position * rope["rope_theta"] ** (-2 * i / dim)
                    sine, cosine = math.sin(angle), math.cos(angle)
                    left, right = head[i], head[i + half]
                    head[i] = left * cosine - right * sine
                    head[i + half] = right * cosine + left * sine
            heads.append(head)
        return heads

    queries, keys, values = (
        [project(token, name, offset + i) for i, token in enumerate(tokens)]
        for name in ("q", "k", "v")
    )
    result = []
    for i, head_queries in enumerate(queries):
        first = max(0, i - config["sliding_window"] + 1) if local else 0
        visible = range(first, i + 1)
        merged = []
        for head, query in enumerate(head_queries):
            kv_head = head // heads_per_group
            scores = [dot(query, keys[j][kv_head]) for j in visible]
            exponentials = [math.exp(score - max(scores)) for score in scores]
            total = sum(exponentials)
            merged.extend(
                sum(w * values[j][kv_head][d] for w, j in zip(exponentials, visible, strict=True)) / total
                for d in range(dim)
            )
        result.append([dot(merged, row) for row in weights["o_proj.weight"]])
    return result


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_config()
        self.tokens = [
            [1, -2, 0.5, 3, 2, 0],
            [0, 1, -0.5, 2, -1, 3],
            [-2, 0, 1, -1, 0.5, 1],
            [2, 1, 3, -1, -2, -0.5],
        ]

    def assert_matches_reference(self, layer_idx, *, local, dtype, atol, rtol=1e-5):
        layer = Gemma4Attention(self.config, layer_idx)
        weights = load_example_weights(layer, dtype)
        states = mx.array([self.tokens, self.tokens[::-1]], dtype=dtype)
        result = layer(states, offset=7)
        expected = mx.array([
            reference_attention(tokens, weights, self.config, local=local, offset=7)
            for tokens in (self.tokens, self.tokens[::-1])
        ])
        self.assertEqual(result.shape, states.shape)
        self.assertEqual(result.dtype, dtype)
        result = result.astype(mx.float32)
        self.assertTrue(
            mx.allclose(result, expected, atol=atol, rtol=rtol).item(),
            f"Maximum absolute error: {mx.max(mx.abs(result - expected)).item():.6g}",
        )

    def test_local_attention_float32_sliding_window_and_gqa(self):
        self.assert_matches_reference(0, local=True, dtype=mx.float32, atol=2e-5)

    def test_global_attention_float32_causality_and_proportional_rope(self):
        self.assert_matches_reference(1, local=False, dtype=mx.float32, atol=2e-5)

    def test_local_and_global_bf16(self):
        for layer_idx in (0, 1):
            with self.subTest(layer_idx=layer_idx):
                self.assert_matches_reference(
                    layer_idx, local=layer_idx == 0, dtype=mx.bfloat16, atol=0.045, rtol=0.02
                )

    def test_reused_projected_kv_align_with_query_suffix(self):
        states = mx.array([self.tokens])
        for layer_idx in (0, 1):
            with self.subTest(layer_idx=layer_idx):
                layer = Gemma4Attention(self.config, layer_idx)
                load_example_weights(layer, mx.float32)
                keys, values = layer.project_kv(states, offset=7)
                self.assertEqual(keys.shape, (1, 2, 4, layer.head_dim))
                self.assertEqual(keys.shape, values.shape)
                full = layer(states, offset=7)
                for last in (1, 2):
                    suffix = states[:, -last:]
                    suffix_output = layer(suffix, offset=11 - last, key_values=(keys, values))
                    self.assertTrue(mx.allclose(full[:, -last:], suffix_output, atol=2e-5).item())

    def test_shared_layer_loads_its_checkpoint_weights_and_can_reuse_kv(self):
        self.config["layer_types"] = ["sliding_attention"] * 2
        self.config["num_kv_shared_layers"] = 1
        producer = Gemma4Attention(self.config, 0)
        load_example_weights(producer, mx.float32)
        consumer = Gemma4Attention(self.config, 1)
        weights = dict(tree_flatten(producer.parameters()))
        expected_names = {
            "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
            "q_norm.weight", "k_norm.weight",
        }
        self.assertEqual({name for name, _ in tree_flatten(consumer.parameters())}, expected_names)
        weights["v_proj.weight"] = mx.zeros_like(weights["v_proj.weight"])
        consumer.load_weights(list(weights.items()), strict=True)

        states = mx.array([self.tokens])
        self.assertTrue(mx.all(consumer(states) == 0).item())
        key_values = producer.project_kv(states, offset=3)
        output = consumer(states, offset=3, key_values=key_values)
        self.assertTrue(mx.allclose(output, producer(states, offset=3)).item())
