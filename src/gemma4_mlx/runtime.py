"""Gemma 4 E2B-it 的本地文本生成和多轮对话接口。"""

import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx

from .chat_template import apply_chat_template
from .generation import generate_tokens
from .model.gemma4 import Gemma4Model
from .sampling import SamplingConfig
from .tokenizer import GemmaTokenizer


class GemmaModel:
    """将模型、Tokenizer 和 checkpoint 的生成设置组合为文本接口。"""

    def __init__(
        self,
        model: Gemma4Model,
        tokenizer: GemmaTokenizer,
        generation_config: Mapping[str, Any],
    ):
        self.model = model
        self.tokenizer = tokenizer
        self._default_sampling = SamplingConfig(
            temperature=generation_config.get("temperature", 1.0) if generation_config.get("do_sample") else 0.0,
            top_k=generation_config.get("top_k", 0),
            top_p=generation_config.get("top_p", 1.0),
        )
        eos = generation_config.get("eos_token_id")
        configured_stops = (eos,) if isinstance(eos, int) else eos or ()
        self.stop_token_ids = frozenset((
            *configured_stops,
            tokenizer.get_special_token_id("<eos>"),
            tokenizer.get_special_token_id("<turn|>"),
        ))

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> "GemmaModel":
        """读取本地模型、Tokenizer 和同目录下的 generation_config.json。"""
        path = Path(model_path)
        directory = path if path.is_dir() else path.parent
        config_path = directory / "generation_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        return cls(Gemma4Model.from_pretrained(path), GemmaTokenizer(directory), config)

    def stream_generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        skip_special_tokens: bool = True,
    ) -> Iterator[str]:
        """续写原始文本。参数为 None 时使用 checkpoint 的采样设置。"""
        if not prompt.startswith("<bos>"):
            prompt = "<bos>" + prompt
        defaults = self._default_sampling
        sampling = SamplingConfig(
            defaults.temperature if temperature is None else temperature,
            defaults.top_k if top_k is None else top_k,
            defaults.top_p if top_p is None else top_p,
        )
        tokens = generate_tokens(
            self.model,
            mx.array([self.tokenizer.encode(prompt)]),
            max_new_tokens=max_new_tokens,
            sampling=sampling,
            stop_token_ids=self.stop_token_ids,
            seed=seed,
        )
        yield from self.tokenizer.decode_stream(tokens, skip_special_tokens=skip_special_tokens)

    def generate(self, prompt: str, **generation_options) -> str:
        """返回完整续写文本。"""
        return "".join(self.stream_generate(prompt, **generation_options))

    def stream_chat(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        enable_thinking: bool = False,
        **generation_options,
    ) -> Iterator[str]:
        """按完整消息历史开启独立会话。Thinking 模式默认保留推理频道标记。"""
        prompt = apply_chat_template(
            messages, enable_thinking=enable_thinking, add_generation_prompt=True
        )
        generation_options.setdefault("skip_special_tokens", not enable_thinking)
        yield from self.stream_generate(prompt, **generation_options)

    def chat(self, messages: Sequence[Mapping[str, object]], **generation_options) -> str:
        """返回助手的完整回复。"""
        return "".join(self.stream_chat(messages, **generation_options))
