import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from gemma4_mlx.model.gemma4 import Gemma4Model
from gemma4_mlx.weights import GemmaWeightsLoader


def tiny_config():
    return {
        "vocab_size": 4,
        "vocab_size_per_layer_input": 4,
        "hidden_size": 2,
        "hidden_size_per_layer_input": 2,
        "intermediate_size": 3,
        "num_hidden_layers": 1,
        "num_kv_shared_layers": 0,
        "layer_types": ["sliding_attention"],
        "hidden_activation": "gelu_pytorch_tanh",
        "use_double_wide_mlp": False,
        "tie_word_embeddings": True,
        "final_logit_softcapping": 2.0,
        "head_dim": 2,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "sliding_window": 2,
        "attention_bias": False,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 10000}},
    }


class WeightLoaderTests(unittest.TestCase):
    def setUp(self):
        self.loader = GemmaWeightsLoader()
        self.config = tiny_config()

    def _make_checkpoint(self, directory):
        model = Gemma4Model(self.config)
        parameters = {
            name: value.astype(mx.bfloat16)
            for name, value in tree_flatten(model.parameters())
        }
        model.load_weights(list(parameters.items()), strict=True)
        weights = {
            "model.language_model." + name.removeprefix("ple.").replace(".ple.", ".", 1): value
            for name, value in parameters.items()
        }
        weights["model.vision_tower.example"] = mx.ones((1,))
        weights["model.embed_audio.embedding_projection.weight"] = mx.ones((1,))
        weights["lm_head.weight"] = parameters["embed_tokens.weight"]
        (directory / "config.json").write_text(json.dumps({"text_config": self.config}))
        return model, weights

    def _assert_matches_checkpoint(self, model, reference):
        ids = mx.array([[1, 0, 2]])
        actual = model(ids)
        self.assertEqual(actual.shape, (1, 3, 4))
        self.assertEqual(actual.dtype, mx.bfloat16)
        self.assertTrue(mx.array_equal(actual, reference(ids)).item())

    def test_single_file_checkpoint_loads_and_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reference, weights = self._make_checkpoint(directory)
            path = directory / "model.safetensors"
            mx.save_safetensors(path, weights)
            self._assert_matches_checkpoint(Gemma4Model.from_pretrained(directory), reference)
            self._assert_matches_checkpoint(Gemma4Model.from_pretrained(path), reference)

    def test_indexed_shards_load_even_when_only_lm_head_alias_is_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reference, weights = self._make_checkpoint(directory)
            del weights["model.language_model.embed_tokens.weight"]
            weight_map = {}
            names = list(weights)
            for i in range(2):
                filename = f"model-{i + 1:05d}-of-00002.safetensors"
                shard = {name: weights[name] for name in names[i::2]}
                mx.save_safetensors(directory / filename, shard)
                weight_map.update(dict.fromkeys(shard, filename))
            index = directory / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": weight_map}))
            self._assert_matches_checkpoint(Gemma4Model.from_pretrained(index), reference)
            self._assert_matches_checkpoint(Gemma4Model.from_pretrained(directory), reference)

    def test_missing_and_inconsistent_shards_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            shard = directory / "part.safetensors"
            index = directory / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"embed_tokens.weight": shard.name}}))
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint shard not found"):
                self.loader.load(index)

            mx.save_safetensors(shard, {"other.weight": mx.ones((2,), dtype=mx.bfloat16)})
            with self.assertRaisesRegex(ValueError, r"Missing: embed_tokens.weight.*other.weight"):
                self.loader.load(index)

    def test_duplicate_names_and_disagreeing_tied_weights_fail(self):
        embedding = mx.ones((4, 2), dtype=mx.bfloat16)
        for checkpoint in (
            {"model.embed_tokens.weight": embedding, "embed_tokens.weight": embedding},
            {"model.embed_tokens.weight": embedding, "lm_head.weight": mx.zeros_like(embedding)},
        ):
            with self.subTest(names=checkpoint.keys()), self.assertRaises(ValueError):
                self.loader.map_weights(checkpoint)

    def test_validation_reports_missing_extra_wrong_shape_and_wrong_dtype(self):
        model = Gemma4Model(self.config)
        weights = {
            name: value.astype(mx.bfloat16)
            for name, value in tree_flatten(model.parameters())
        }
        del weights["layers.0.layer_scalar"]
        weights["extra.weight"] = mx.ones((1,))
        weights["embed_tokens.weight"] = mx.ones((5, 2), dtype=mx.bfloat16)
        weights["norm.weight"] = mx.ones((2,))
        with self.assertRaises(ValueError) as context:
            self.loader.validate_weights(model, weights)
        message = str(context.exception)
        self.assertIn("Missing weights: layers.0.layer_scalar", message)
        self.assertIn("Unexpected weights: extra.weight", message)
        self.assertIn("embed_tokens.weight: expected shape (4, 2), got (5, 2)", message)
        self.assertIn("norm.weight: expected BF16", message)
