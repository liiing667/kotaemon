"""Memory-bounded assembly of retrieval evidence for an LLM context.

The evidence panel still receives every retrieved document independently.
This helper only bounds the *model-facing* context so a large corpus of
~64 KiB chunks does not require concatenating and tokenizing all chunks into
one large temporary string.
"""

from __future__ import annotations

from typing import Callable, Iterable

TokenCounter = Callable[[str], int]
TextTruncator = Callable[[str, int], str]


def count_tokens(text: str, encoder=None) -> int:
    if encoder is None:
        from kotaemon.tokenization import count_tokens as default_count_tokens

        return default_count_tokens(text)
    return len(encoder.encode(text or ""))


def truncate_to_token_budget(text: str, max_tokens: int, encoder=None) -> str:
    if encoder is None:
        from kotaemon.tokenization import truncate_to_token_budget as default_truncate

        return default_truncate(text, max_tokens)
    token_ids = encoder.encode(text or "")
    if len(token_ids) <= max_tokens:
        return text or ""
    return encoder.decode(token_ids[:max_tokens])


def assemble_bounded_evidence(
    sections: Iterable[str],
    max_tokens: int | None,
    *,
    token_counter: TokenCounter | None = None,
    truncator: TextTruncator | None = None,
) -> str:
    """Concatenate evidence sections without exceeding the token budget.

    Sections are processed one at a time.  A section that does not fit is
    truncated to the remaining budget; later sections are not added to the
    model context.  The caller remains responsible for rendering and showing
    all retrieved documents in the evidence panel.
    """
    if max_tokens is None:
        return "".join(section or "" for section in sections)

    max_tokens = int(max_tokens)
    if max_tokens <= 0:
        return ""

    count = token_counter or count_tokens
    truncate = truncator or truncate_to_token_budget
    parts: list[str] = []
    used = 0

    for section in sections:
        if not section:
            continue

        section_tokens = count(section)
        if used + section_tokens <= max_tokens:
            parts.append(section)
            used += section_tokens
            continue

        remaining = max_tokens - used
        if remaining <= 0:
            break

        truncated = truncate(section, remaining)
        if truncated:
            parts.append(truncated)
        break

    evidence = "".join(parts)

    # Boundary merges are normally harmless, but enforce the contract with
    # one final bounded check.  The candidate is already budget-sized, so this
    # does not tokenize the full 64-chunk corpus.
    if count(evidence) > max_tokens:
        evidence = truncate(evidence, max_tokens)

    return evidence
