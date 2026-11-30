"""Gemma 4 文本模型的会话级 K/V 缓存。"""

from contextlib import contextmanager
from threading import Lock

import mlx.core as mx


class KVCache:
    """由 `Gemma4Model.make_cache()` 创建。每条独立会话使用一个实例。"""

    def __init__(self, windows: dict[int, int | None], *, owner: object):
        self._windows = windows.copy()
        self._owner = owner
        self._lock = Lock()
        self.clear()

    @property
    def position(self) -> int:
        """下一片段首个 token 的绝对位置。"""
        with self._lock:
            return self._position

    @property
    def layer_lengths(self) -> dict[int, int]:
        """返回各存储层的有效 token 数，按层索引访问。"""
        with self._lock:
            return {
                index: min(self._position, keys.shape[-2])
                for index, (keys, _) in self._layers.items()
            }

    def clear(self) -> None:
        """释放本会话持有的 K/V，并把绝对位置重置为零。"""
        with self._lock:
            self._layers = {}
            self._position = 0
            self._batch_size = None

    @contextmanager
    def _advance(self, owner: object, batch_size: int, count: int):
        with self._lock:
            if owner is not self._owner:
                raise ValueError("KV cache belongs to a different model")
            if self._batch_size is not None and batch_size != self._batch_size:
                raise ValueError("Batch size changed while reusing a KV cache")

            pending = {}

            def append(index, kv):
                previous = self._layers.get(index)
                window = self._windows[index]
                if window is None:
                    stored = tuple(
                        _append_global(previous[i] if previous is not None else None, item, self._position)
                        for i, item in enumerate(kv)
                    )
                    visible = tuple(item[..., : self._position + count, :] for item in stored)
                else:
                    stored, visible = _append_local(previous, kv, window)
                pending[index] = stored
                return visible

            yield self._position, append

            # Materialize the retained arrays before publishing the next position.
            mx.eval(pending)
            self._layers = pending
            self._position += count
            self._batch_size = batch_size


def _append_global(previous: mx.array | None, current: mx.array, position: int) -> mx.array:
    length = position + current.shape[-2]
    capacity = previous.shape[-2] if previous is not None else 0
    if length > capacity:
        new_capacity = max(2 * capacity, ((length + 255) // 256) * 256)
        pad_shape = (*current.shape[:-2], new_capacity - capacity, current.shape[-1])
        padding = mx.zeros(pad_shape, dtype=current.dtype)
        previous = mx.concatenate((previous, padding), axis=-2) if previous is not None else padding
    return mx.slice_update(previous, current, mx.array([position]), axes=(2,))


def _append_local(previous, current, window):
    # The first query needs up to window - 1 historical keys. Every query in
    # this chunk also needs its own key, even when the chunk exceeds the window.
    visible = current
    if previous is not None and window > 1:
        visible = tuple(
            mx.concatenate((past[..., -(window - 1) :, :], item), axis=-2)
            for past, item in zip(previous, current, strict=True)
        )
    length = visible[0].shape[-2]
    if length <= window:
        return visible, visible
    # Gather into a separate allocation so a short tail doesn't retain a long prefill.
    tail = mx.arange(length - window, length)
    stored = tuple(mx.take(item, tail, axis=-2) for item in visible)
    return stored, visible
