"""读取 Gemma 4 Safetensors，并验证文本模型权重。"""

import json
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


_NON_TEXT = ("audio_tower.", "vision_tower.", "embed_audio.", "embed_vision.")
_MODEL_PLE = ("embed_tokens_per_layer.", "per_layer_model_projection.", "per_layer_projection_norm.")
_LAYER_PLE = ("per_layer_input_gate.", "per_layer_projection.", "post_per_layer_input_norm.")
_TIED_PARAMETERS = ("weight", "scales", "biases")
_DTYPE_LABELS = {mx.uint32: "U32", mx.bfloat16: "BF16", mx.float16: "FP16", mx.float32: "FP32"}


class GemmaWeightsLoader:
    """将本地 checkpoint 的文本张量转换为 MLX 参数名称。"""

    def quantization_options(self, config: Mapping) -> dict[str, int | str]:
        """读取 MLX affine 4-bit checkpoint 的全局量化参数。"""
        primary = config.get("quantization")
        alternate = config.get("quantization_config")
        options = primary if primary is not None else alternate
        if options is None:
            return {}
        if primary is not None and alternate is not None and primary != alternate:
            raise ValueError("quantization and quantization_config disagree")
        if not isinstance(options, dict):
            raise ValueError("Expected an object for checkpoint quantization")
        group_size = options.get("group_size")
        bits = options.get("bits")
        mode = options.get("mode", "affine")
        if (
            type(group_size) is not int or group_size not in (32, 64, 128)
            or type(bits) is not int or bits != 4
            or mode != "affine"
        ):
            raise ValueError(f"Unsupported checkpoint quantization: {options!r}")
        return {"group_size": group_size, "bits": bits, "mode": mode}

    def load(self, model_path: str | Path) -> dict[str, mx.array]:
        """读取单个 Safetensors 文件、分片索引，或包含其一的模型目录。"""
        path = Path(model_path)
        if path.is_dir():
            index = path / "model.safetensors.index.json"
            path = index if index.is_file() else path / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint weights not found: {path}")
        if path.name.endswith(".safetensors.index.json"):
            return self._load_shards(path)
        if path.suffix != ".safetensors":
            raise ValueError(f"Expected a Safetensors file or shard index: {path}")
        return mx.load(path, stream=mx.cpu)

    def _load_shards(self, index: Path) -> dict[str, mx.array]:
        document = json.loads(index.read_text(encoding="utf-8"))
        weight_map = document.get("weight_map") if isinstance(document, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Missing or empty weight_map in {index}")

        names_by_shard = defaultdict(set)
        for name, filename in weight_map.items():
            if not name or not isinstance(filename, str):
                raise ValueError(f"Invalid weight_map entry for {name!r} in {index}")
            shard = Path(filename)
            if shard.is_absolute() or ".." in shard.parts or shard.suffix != ".safetensors":
                raise ValueError(f"Invalid shard path for {name!r}: {filename!r}")
            names_by_shard[shard].add(name)

        weights = {}
        for shard, expected in names_by_shard.items():
            path = index.parent / shard
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint shard not found: {path}")
            contents = mx.load(path, stream=mx.cpu)
            missing = expected - contents.keys()
            extra = contents.keys() - expected
            if missing or extra:
                raise ValueError(
                    f"Shard {shard} disagrees with {index.name}. "
                    f"Missing: {', '.join(sorted(missing)) or '(none)'}. "
                    f"Unindexed or in wrong shard: {', '.join(sorted(extra)) or '(none)'}."
                )
            weights.update(contents)
        return weights

    def map_weights(self, weights: Mapping[str, mx.array]) -> dict[str, mx.array]:
        """保留文本权重，映射 PLE 子模块并合并 tied embedding 的别名。"""
        mapped = {}
        tied_head = {}
        for original, value in weights.items():
            name = original.removeprefix("model.")
            if name.startswith(_NON_TEXT):
                continue
            name = name.removeprefix("language_model.").removeprefix("model.")
            module, _, parameter = name.partition(".")
            if module == "lm_head" and parameter in _TIED_PARAMETERS:
                if parameter in tied_head:
                    raise ValueError(f"Duplicate tied LM head parameter: {original}")
                tied_head[parameter] = value
                continue
            if name.startswith(_MODEL_PLE):
                name = "ple." + name
            elif name.startswith("layers."):
                parts = name.split(".", 2)
                if len(parts) == 3 and parts[2].startswith(_LAYER_PLE):
                    name = f"{parts[0]}.{parts[1]}.ple.{parts[2]}"
            if name in mapped:
                raise ValueError(f"Duplicate text weight after mapping: {original} -> {name}")
            mapped[name] = value

        for parameter, value in tied_head.items():
            name = f"embed_tokens.{parameter}"
            embedding = mapped.setdefault(name, value)
            if embedding is not value and (
                embedding.shape != value.shape
                or embedding.dtype != value.dtype
                or not mx.array_equal(embedding, value, stream=mx.cpu).item()
            ):
                raise ValueError(f"Tied lm_head.{parameter} disagrees with {name}")
        return mapped

    def validate_weights(
        self,
        model: nn.Module,
        weights: Mapping[str, mx.array],
        *,
        dtype_for: Callable[[str, mx.array], mx.Dtype] | None = None,
    ) -> None:
        """一次报告所有缺失、多余、形状不符和类型不符的文本参数。"""
        expected = dict(tree_flatten(model.parameters()))
        errors = []
        missing = expected.keys() - weights.keys()
        extra = weights.keys() - expected.keys()
        if missing:
            errors.append(f"Missing weights: {', '.join(sorted(missing))}")
        if extra:
            errors.append(f"Unexpected weights: {', '.join(sorted(extra))}")
        for name in sorted(expected.keys() & weights.keys()):
            actual = weights[name]
            if actual.shape != expected[name].shape:
                errors.append(f"{name}: expected shape {expected[name].shape}, got {actual.shape}")
            template = expected[name]
            dtype = mx.uint32 if template.dtype == mx.uint32 else mx.bfloat16
            if dtype_for is not None:
                dtype = dtype_for(name, template)
            if actual.dtype != dtype:
                label = _DTYPE_LABELS[dtype]
                errors.append(f"{name}: expected {label}, got {actual.dtype}")
        if errors:
            raise ValueError("Invalid text checkpoint weights:\n" + "\n".join(errors))
