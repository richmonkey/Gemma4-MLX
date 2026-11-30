"""Text tokenization using the official Gemma 4 tokenizer.json."""

from collections.abc import Iterable, Iterator
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream


class GemmaTokenizer:
    """Load tokenizer.json from a checkpoint directory or a file path."""

    def __init__(self, model_path: str | Path):
        path = Path(model_path)
        if path.is_dir():
            path /= "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")

        self._tokenizer = Tokenizer.from_file(str(path))
        self._special_token_ids = {
            token.content: token_id
            for token_id, token in self._tokenizer.get_added_tokens_decoder().items()
            if token.special
        }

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
