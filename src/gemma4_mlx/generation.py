"""以 KV Cache 驱动单序列的 prefill 和自回归 decode。"""

import secrets
from collections.abc import Collection, Iterator

import mlx.core as mx

from .cache import KVCache
from .model.gemma4 import Gemma4Model
from .sampling import SamplingConfig


def prefill(model: Gemma4Model, input_ids: mx.array) -> tuple[mx.array, KVCache]:
    """一次处理完整 Prompt，返回最后一个位置的词表 logits 和新缓存。"""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Generation expects one prompt with shape [1, tokens]")
    cache = model.make_cache()
    return model(input_ids, cache=cache, logits_to_keep=1)[0, -1], cache


def decode(model: Gemma4Model, token_id: int, cache: KVCache) -> mx.array:
    """将上一个生成 token 追加到缓存，返回下一位置的词表 logits。"""
    if cache.position == 0:
        raise ValueError("Decode requires a populated prompt cache")
    return model(mx.array([[token_id]]), cache=cache, logits_to_keep=1)[0, -1]


def generate_tokens(
    model: Gemma4Model,
    input_ids: mx.array,
    *,
    max_new_tokens: int,
    sampling: SamplingConfig = SamplingConfig(),
    stop_token_ids: Collection[int] = (),
    seed: int | None = None,
) -> Iterator[int]:
    """逐个生成新 ID。遇到停止 ID 时结束，停止 ID 不进入输出。"""
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if max_new_tokens == 0:
        return
    stops = frozenset(stop_token_ids)
    key = None
    if sampling.temperature > 0:
        key = mx.random.key(secrets.randbits(32) if seed is None else seed)
    logits, cache = prefill(model, input_ids)
    for step in range(max_new_tokens):
        sample_key = None
        if key is not None:
            key, sample_key = mx.random.split(key)
        token_id = sampling.sample(logits, key=sample_key).item()
        if token_id in stops:
            return
        yield token_id
        if step + 1 < max_new_tokens:
            logits = decode(model, token_id, cache)
