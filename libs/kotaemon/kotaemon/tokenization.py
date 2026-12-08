"""Tokenization helpers that preserve literal special-token spellings."""

from __future__ import annotations

from functools import lru_cache

try:  # The application environment includes tiktoken.
    import tiktoken
except ImportError:  # pragma: no cover - minimal unit-test environments
    tiktoken = None  # type: ignore[assignment]


@lru_cache(maxsize=4)
def get_tiktoken_encoder(model: str = "gpt-3.5-turbo"):
    """Return a cached tiktoken encoder."""
    if tiktoken is None:
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        try:
            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            # Offline/minimal environments still need the application path to
            # work; callers use the deterministic character-based fallback.
            return None


def encode_plain_text(text: str, encoder=None) -> list[int]:
    """Encode source text as ordinary text.

    A document may literally contain ``<|endoftext|>``.  It is source data and
    must be retained and sent to the model as characters rather than being
    rejected as a disallowed special token or encoded as the control token.
    ``disallowed_special=()`` makes tiktoken encode the spelling naturally.
    """
    enc = encoder or get_tiktoken_encoder()
    if enc is None:
        raise RuntimeError("A tiktoken encoder is not available")
    return enc.encode(
        text or "",
        allowed_special=set(),
        disallowed_special=(),
    )


def count_tokens(text: str, encoder=None) -> int:
    try:
        return len(encode_plain_text(text, encoder=encoder))
    except Exception:
        return max(1, len(text or "") // 4)


def truncate_to_token_budget(text: str, max_tokens: int, encoder=None) -> str:
    """Truncate text to at most ``max_tokens`` ordinary tokens."""
    if max_tokens <= 0:
        return ""
    try:
        enc = encoder or get_tiktoken_encoder()
        token_ids = encode_plain_text(text, encoder=enc)
        if len(token_ids) <= max_tokens:
            return text or ""
        return enc.decode(token_ids[:max_tokens])
    except Exception:
        return (text or "")[: max(0, max_tokens * 4)]


def safe_token_encode(text: str) -> list[int]:
    """Callable compatible with LlamaIndex tokenizer arguments."""
    return encode_plain_text(text)
