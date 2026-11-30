"""Local Gemma 4 utilities."""

from .chat_template import apply_chat_template
from .tokenizer import GemmaTokenizer

__all__ = ["GemmaTokenizer", "apply_chat_template", "GemmaModel"]


def __getattr__(name: str):
    if name == "GemmaModel":
        from .runtime import GemmaModel

        return GemmaModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
