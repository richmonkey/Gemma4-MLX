"""Text tokenization for Gemma 4 JSON and GGUF vocabularies."""

from collections.abc import Iterable, Iterator
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers
from tokenizers.decoders import DecodeStream


class GemmaTokenizer:
    """Encode and stream-decode text with the Gemma 4 tokenizer."""

    def __init__(self, model_path: str | Path):
        path = Path(model_path)
        if path.is_dir():
            path /= "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")

        self._set_tokenizer(Tokenizer.from_file(str(path)))

    def _set_tokenizer(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        self._special_token_ids = {
            token.content: token_id
            for token_id, token in self._tokenizer.get_added_tokens_decoder().items()
            if token.special
        }

    @classmethod
    def _from_gguf(cls, tokens: list, merges: list, types: list, unknown_id: int) -> "GemmaTokenizer":
        if (
            not isinstance(tokens, list) or not tokens
            or not all(isinstance(token, str) and token for token in tokens)
            or len(set(tokens)) != len(tokens)
        ):
            raise ValueError("Invalid GGUF tokenizer.ggml.tokens")
        if not isinstance(types, list) or len(types) != len(tokens) or not all(
            type(kind) is int and kind in (1, 3, 4, 6) for kind in types
        ):
            raise ValueError("Invalid GGUF tokenizer.ggml.token_type")
        if type(unknown_id) is not int or not 0 <= unknown_id < len(tokens) or tokens[unknown_id] != "<unk>":
            raise ValueError("Invalid GGUF tokenizer.ggml.unknown_token_id")
        if not isinstance(merges, list) or not all(
            isinstance(merge, str) and merge.count(" ") == 1
            and not merge.startswith(" ") and not merge.endswith(" ") for merge in merges
        ):
            raise ValueError("Invalid GGUF tokenizer.ggml.merges")

        vocab = {token: index for index, token in enumerate(tokens)}
        pairs = [tuple(merge.split(" ", 1)) for merge in merges]
        try:
            model = models.BPE(vocab, pairs, unk_token="<unk>", fuse_unk=True, byte_fallback=True)
        except Exception as exc:
            raise ValueError(f"Invalid GGUF BPE vocabulary or merge rule: {exc}") from exc
        tokenizer = Tokenizer(model)
        tokenizer.normalizer = normalizers.Replace(" ", "▁")
        tokenizer.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous")
        tokenizer.decoder = decoders.Sequence([
            decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
        ])
        tokenizer.add_special_tokens([
            AddedToken(token, normalized=False, special=True)
            for token, kind in zip(tokens, types) if kind in (3, 4)
        ])
        instance = cls.__new__(cls)
        instance._set_tokenizer(tokenizer)
        return instance

    def encode(self, text: str) -> list[int]:
        """Encode raw text and any explicit special tokens it contains."""
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = False) -> str:
        """Decode token IDs, preserving literal special tokens by default."""
        return self._tokenizer.decode(list(token_ids), skip_special_tokens=skip_special_tokens)

    def get_special_token_id(self, token: str) -> int:
        """Look up a registered special token, raising KeyError if absent."""
        return self._special_token_ids[token]

    def decode_stream(
        self, token_ids: Iterable[int], *, skip_special_tokens: bool = False
    ) -> Iterator[str]:
        """Yield decoded chunks and flush any buffered bytes at end of input.

        A truncated byte sequence can add replacement characters to the final
        chunk. Text already yielded stays available to the caller.
        """
        stream = DecodeStream(skip_special_tokens=skip_special_tokens)
        pending = []
        for token_id in token_ids:
            pending.append(token_id)
            chunk = stream.step(self._tokenizer, token_id)
            if chunk:
                pending.clear()
                yield chunk

        if pending:
            tail = self.decode(pending, skip_special_tokens=skip_special_tokens)
            if tail:
                yield tail
