import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from gemma4_mlx.gguf import _LAYER_NAMES, _MODEL_NAMES, gguf_text_config, gguf_weight_dtype
from gemma4_mlx.model.gemma4 import Gemma4Model
from gemma4_mlx.runtime import GemmaModel
from gemma4_mlx.tokenizer import GemmaTokenizer
from test_weights import tiny_config


class GGUFModelTests(unittest.TestCase):
    def test_text_config_uses_gguf_layout_and_rope_factors(self):
        metadata = {
            "general.architecture": "gemma4",
            "general.type": "model",
            "general.file_type": mx.array(2),
            "tokenizer.ggml.tokens": ["token"] * 262144,
        }
        metadata.update({
            f"gemma4.{key}": mx.array(value)
            for key, value in {
                "block_count": 35,
                "embedding_length": 1536,
                "embedding_length_per_layer_input": 256,
                "attention.shared_kv_layers": 20,
                "attention.head_count": 8,
                "attention.head_count_kv": 1,
                "attention.key_length_swa": 256,
                "attention.value_length_swa": 256,
                "attention.key_length": 512,
                "attention.value_length": 512,
                "attention.sliding_window": 512,
                "attention.sliding_window_pattern": ([True] * 4 + [False]) * 7,
                "feed_forward_length": [6144] * 15 + [12288] * 20,
                "rope.dimension_count_swa": 256,
                "rope.dimension_count": 512,
                "rope.freq_base_swa": 10000,
                "rope.freq_base": 1000000,
                "attention.layer_norm_rms_epsilon": 1e-6,
                "final_logit_softcapping": 30.0,
            }.items()
        })
        factors = mx.array([1.0] * 64 + [1e30] * 192)
        config = gguf_text_config(metadata, factors)
        self.assertEqual(config["vocab_size"], 262144)
        self.assertEqual(config["layer_types"][3:5], ["sliding_attention", "full_attention"])
        self.assertEqual(config["rope_parameters"]["full_attention"]["partial_rotary_factor"], 0.25)
        with self.assertRaisesRegex(ValueError, r"Invalid GGUF rope_freqs\.weight"):
            gguf_text_config(metadata, factors[::-1])
        invalid = metadata | {"gemma4.feed_forward_length": mx.array([6144] * 35)}
        with self.assertRaisesRegex(ValueError, "feedforward width"):
            gguf_text_config(invalid, factors)

    def setUp(self):
        self.config = tiny_config() | {
            "hidden_size": 64, "head_dim": 64, "hidden_size_per_layer_input": 64,
            "intermediate_size": 64, "num_hidden_layers": 2, "num_kv_shared_layers": 1,
            "layer_types": ["sliding_attention"] * 2,
        }

    def _weights(self):
        source = Gemma4Model(self.config)
        attention = source.layers[1].self_attn
        del attention.k_proj, attention.v_proj, attention.k_norm

        def quantization_for(name, module):
            if not hasattr(module, "to_quantized") or name == "ple.per_layer_model_projection":
                return False
            return {"bits": 8 if name == "embed_tokens" else 4, "group_size": 32}

        nn.quantize(source, class_predicate=quantization_for)
        global_names = {value: key for key, value in _MODEL_NAMES.items()}
        layer_names = {value: key for key, value in _LAYER_NAMES.items()}
        tensors = {}
        for name, array in tree_flatten(source.parameters()):
            if name.startswith("layers."):
                _, index, rest = name.split(".", 2)
                module, _, field = rest.rpartition(".")
                original = (
                    f"blk.{index}.layer_output_scale.weight" if rest == "layer_scalar"
                    else f"blk.{index}.{layer_names[module]}.{field}"
                )
            else:
                module, _, field = name.rpartition(".")
                original = f"{global_names[module]}.{field}"
            tensors[original] = array.astype(gguf_weight_dtype(name, array))
        return tensors

    def _load(self, tensors):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.touch()
            with (
                patch("gemma4_mlx.model.gemma4.gguf_text_config", return_value=self.config),
                patch("gemma4_mlx.model.gemma4.mx.load", return_value=(tensors, {})) as load,
            ):
                model = Gemma4Model.from_pretrained(path)
                load.assert_called_once_with(path, format="gguf", return_metadata=True, stream=mx.cpu)
                return model

    def test_mixed_quantized_layers_match_explicit_dequantization(self):
        weights = self._weights()
        model = self._load(weights)
        embedding = model.embed_tokens
        self.assertEqual((embedding.bits, embedding.group_size), (8, 32))
        self.assertEqual(model.ple.embed_tokens_per_layer.bits, 4)
        self.assertEqual(model.ple.per_layer_model_projection.weight.dtype, mx.float16)
        self.assertNotIn("v_proj", model.layers[1].self_attn)
        self.assertIs(model.layers[0].layer_scalar, weights["blk.0.layer_output_scale.weight"])
        linear = model.layers[0].self_attn.q_proj

        def dense(name, bits):
            return mx.dequantize(
                weights[name + ".weight"], weights[name + ".scales"],
                weights[name + ".biases"], group_size=32, bits=bits,
            )

        ids = mx.array([[1, 0, 2]])
        table = dense("token_embd", 8)
        inputs = table[ids]
        self.assertTrue(mx.array_equal(embedding(ids), inputs).item())
        self.assertTrue(
            mx.array_equal(model.ple.embed_tokens_per_layer(ids), dense("per_layer_token_embd", 4)[ids]).item()
        )
        self.assertTrue(mx.allclose(embedding.as_linear(inputs), inputs @ table.T, atol=0.002).item())
        self.assertTrue(mx.allclose(linear(inputs), inputs @ dense("blk.0.attn_q", 4).T, atol=0.002).item())
        self.assertEqual(model(ids).shape, (1, 3, 4))

    def test_invalid_packed_parameters_and_incomplete_kv_fail_strict_loading(self):
        weights = self._weights()
        cases = [
            ("token_embd.scales", None, r"Missing weights: embed_tokens\.scales"),
            ("token_embd.weight", mx.zeros((4, 8), dtype=mx.uint32), r"expected shape \(4, 16\)"),
            ("blk.1.attn_k_norm.weight", mx.ones((64,)), r"Missing weights: layers\.1\.self_attn\.k_proj"),
            ("blk.0.attn_k_norm.weight", None, r"Missing weights: layers\.0\.self_attn\.k_norm\.weight"),
            ("blk.1.layer_output_scale.weight", None, r"Missing weights: layers\.1\.layer_scalar"),
        ]
        for key, replacement, message in cases:
            with self.subTest(key=key):
                invalid = dict(weights)
                if replacement is None:
                    del invalid[key]
                else:
                    invalid[key] = replacement
                with self.assertRaisesRegex(ValueError, message):
                    self._load(invalid)


class GGUFTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tokens = [
            "<unk>", "<bos>", "<eos>", "<turn|>", "<|tool_response>", "a", "b", "ab", "▁",
            "<0xE4>", "<0xBD>", "<0xA0>",
        ]
        self.types = [3, 3, 3, 3, 4, 1, 1, 1, 1, 6, 6, 6]

    def test_generation_metadata_and_tokenizer_stream(self):
        fields = {
            "model": "gemma4", "add_space_prefix": False, "add_bos_token": True,
            "tokens": self.tokens, "merges": ["a b"], "token_type": self.types,
            "unknown_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
        }
        metadata = {f"tokenizer.ggml.{key}": value for key, value in fields.items()}
        metadata.update({"general.sampling.temp": 1.0, "general.sampling.top_k": 64,
                         "general.sampling.top_p": 0.95})
        runtime = GemmaModel._from_gguf_metadata(None, metadata)
        self.assertEqual(runtime.stop_token_ids, {2, 3, 4})
        self.assertEqual(runtime._default_sampling.top_k, 64)
        self.assertEqual(runtime.tokenizer.encode("<bos>ab 你<turn|>"), [1, 7, 8, 9, 10, 11, 3])
        stream = runtime.tokenizer.decode_stream([1, 7, 8, 9, 10, 11, 3], skip_special_tokens=True)
        self.assertEqual("".join(stream), "ab 你")
        with self.assertRaisesRegex(ValueError, "eos_token_id disagrees"):
            GemmaModel._from_gguf_metadata(None, metadata | {"tokenizer.ggml.eos_token_id": 1})

    def test_invalid_vocab_and_merges_fail_before_encoding(self):
        with self.assertRaisesRegex(ValueError, r"Invalid GGUF tokenizer\.ggml\.tokens"):
            GemmaTokenizer._from_gguf(self.tokens + ["a"], [], self.types + [1], 0)
        with self.assertRaisesRegex(ValueError, "Invalid GGUF BPE vocabulary or merge rule"):
            GemmaTokenizer._from_gguf(self.tokens, ["a z"], self.types, 0)

    def test_gguf_vocabulary_preserves_a_token_that_hf_pruned(self):
        raw_bytes = ["<0xF0>", "<0xA1>", "<0x89>", "<0xBA>"]
        tokenizer = GemmaTokenizer._from_gguf(
            self.tokens + raw_bytes + ["𡉺"], [], self.types + [6] * 4 + [1], 0
        )
        token_id = len(self.tokens) + len(raw_bytes)
        self.assertEqual(tokenizer.encode("𡉺"), [token_id])
        self.assertEqual(tokenizer.decode([token_id]), "𡉺")
