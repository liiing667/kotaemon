"""Dependency-light helpers for inline citation parsing and rendering.

The citation protocol used by :class:`AnswerWithInlineCitation` can contain
both ASCII markers (``[1]``) and CJK markers (``【2】``).  Keeping the parser
and renderer in this module makes the streaming boundary handling independent
of the heavier QA stack and allows the final evidence consumer to reuse the
same canonical IDs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterator

# A single marker may contain several comma-separated IDs, e.g. ``[1, 2]`` or
# ``【1，2】``.  The opening and closing brackets must match.
CITATION_MARKER_RE = re.compile(
    r"(?P<ascii>\[(?P<ascii_ids>\d+(?:\s*[,，、]\s*\d+)*)\])"
    r"|(?P<cjk>【(?P<cjk_ids>\d+(?:\s*[,，、]\s*\d+)*)】)"
)

# ``FINAL ANSWER`` may be split across stream chunks; callers accumulate the
# raw stream before calling :func:`extract_final_answer`.  The separator and
# optional colon are tolerated because small models vary formatting.
FINAL_ANSWER_RE = re.compile(
    r"FINAL\s+ANSWER\s*[:：]?",
    flags=re.IGNORECASE,
)

CITATION_HEADER_RE = re.compile(
    r"^\s*CITATION\s*(?:LIST\s*)?(?:[:：]\s*)?"
    r"(?P<marker>\[\s*\d+(?:\s*[,，、]\s*\d+)*\s*\]"
    r"|【\s*\d+(?:\s*[,，、]\s*\d+)*\s*】)?\s*$",
    flags=re.IGNORECASE,
)

PHRASE_LABEL_RE = re.compile(
    r"^\s*(?P<kind>START|END)[\s_-]*PHRASE\s*[:：]\s*(?P<phrase>.*?)\s*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class CitationMarker:
    """One citation marker occurrence in an answer."""

    citation_id: int
    raw: str
    style: str  # "ascii" or "cjk"
    start: int
    end: int


@dataclass
class CitationReference:
    """A citation block extracted from the model's citation list."""

    citation_id: int | None = None
    start_phrase: str | None = None
    end_phrase: str | None = None
    style: str | None = None


def parse_citation_ids(value: str) -> list[int]:
    """Parse the numeric part of a citation marker."""
    return [int(part) for part in re.findall(r"\d+", value or "")]


def iter_citation_markers(text: str) -> Iterator[CitationMarker]:
    """Yield every citation marker in ``text`` in document order."""
    for match in CITATION_MARKER_RE.finditer(text):
        if match.group("ascii") is not None:
            raw = match.group("ascii")
            ids = parse_citation_ids(match.group("ascii_ids"))
            style = "ascii"
        else:
            raw = match.group("cjk")
            ids = parse_citation_ids(match.group("cjk_ids"))
            style = "cjk"

        for citation_id in ids:
            # For merged markers the same source span is represented by each
            # ID.  The span offsets describe the whole merged token.
            yield CitationMarker(
                citation_id=citation_id,
                raw=raw,
                style=style,
                start=match.start(),
                end=match.end(),
            )


def find_citation_ids(text: str) -> list[int]:
    """Return citation IDs in first-occurrence order, without duplicates."""
    seen: set[int] = set()
    result: list[int] = []
    for marker in iter_citation_markers(text):
        if marker.citation_id not in seen:
            seen.add(marker.citation_id)
            result.append(marker.citation_id)
    return result


def normalize_evidence_text(text: str | None) -> str:
    """Normalize evidence for phrase matching.

    The historical matcher lower-cases text and turns line breaks into spaces.
    """
    return (text or "").lower().replace("\n", " ")


def resolve_phrase_span(
    start_phrase: str | None,
    end_phrase: str | None,
    context: str,
    *,
    min_length: int = 5,
    max_excerpt_length: int = 300,
    allow_fuzzy: bool = True,
) -> tuple[tuple[int, int] | None, int]:
    """Resolve a citation phrase pair to a character span in normalized text.

    Exact substring matches are preferred because generated citation phrases
    are copied from evidence.  Fuzzy longest-match remains as a fallback for
    small models that lightly alter punctuation or wording.
    """
    context_norm = normalize_evidence_text(context)
    start_norm = normalize_evidence_text(start_phrase) if start_phrase else ""
    end_norm = normalize_evidence_text(end_phrase) if end_phrase else ""

    start_pos = context_norm.find(start_norm) if start_norm else -1
    end_pos = context_norm.find(end_norm) if end_norm else -1

    if start_pos >= 0 and end_pos >= 0:
        start_idx = start_pos
        end_idx = end_pos + len(end_norm)
        if end_idx < start_idx:
            start_idx = end_pos
            end_idx = start_pos + len(start_norm)
        if end_idx - start_idx > max_excerpt_length:
            end_idx = start_idx + max_excerpt_length
        return (start_idx, end_idx), end_idx - start_idx

    if not allow_fuzzy:
        return None, 0

    matches: list[tuple[int, int]] = []
    matched_length = 0
    for phrase in (start_norm, end_norm):
        if not phrase:
            continue
        match = SequenceMatcher(
            None, phrase, context_norm, autojunk=False
        ).find_longest_match()
        if match.size > max(len(phrase) * 0.35, min_length):
            matches.append((match.b, match.b + match.size))
            matched_length += match.size

    if len(matches) == 2 and matches[1][0] < matches[0][0]:
        matches = [matches[0]]

    if not matches:
        return None, 0

    start_idx = min(start for start, _ in matches)
    end_idx = max(end for _, end in matches)
    if end_idx - start_idx > max_excerpt_length:
        end_idx = start_idx + max_excerpt_length
    return (start_idx, end_idx), matched_length


def extract_final_answer(
    raw_output: str, *, require_marker: bool = True
) -> tuple[str, bool]:
    """Extract the answer section from a complete citation-protocol response.

    Returns ``(answer, found_marker)``.  When ``require_marker`` is false and
    no marker exists, the complete raw output is returned as a fallback.
    """
    match = FINAL_ANSWER_RE.search(raw_output or "")
    if match is None:
        if require_marker:
            return "", False
        return (raw_output or "").strip(), False

    # Remove protocol framing whitespace while preserving the answer's
    # internal paragraphs and citation text.
    answer = raw_output[match.end() :].strip()
    return answer, True


class FinalAnswerStreamParser:
    """Accumulate stream chunks and emit only newly available answer text.

    The parser is intentionally boundary-independent: a marker or citation
    token may arrive in any chunk split.  Call :meth:`feed` for each model
    chunk and :meth:`finish` after the stream ends.
    """

    def __init__(self) -> None:
        self.raw = ""
        self._emitted_length = 0
        self._answer = ""
        self.found_marker = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self.raw += chunk
        return self.poll()

    def poll(self) -> str:
        answer, found = extract_final_answer(self.raw, require_marker=True)
        if not found:
            return ""

        self.found_marker = True
        self._answer = answer
        if len(answer) < self._emitted_length:
            # The accumulated answer can only grow in normal streaming; this
            # guard keeps the delta correct if a caller replays/reset text.
            self._emitted_length = 0

        delta = answer[self._emitted_length :]
        self._emitted_length = len(answer)
        return delta

    def finish(self) -> str:
        answer, found = extract_final_answer(self.raw, require_marker=False)
        self.found_marker = found
        self._answer = answer
        return answer

    @property
    def answer(self) -> str:
        return self._answer


def parse_citation_protocol(raw_output: str) -> list[CitationReference]:
    """Parse ``CITATION n`` blocks and their start/end phrases.

    Both ``CITATION[1]`` and ``CITATION【2】`` headers are accepted, as are
    phrase labels using underscores, spaces or hyphens and ASCII/CJK colons.
    """
    references: list[CitationReference] = []
    current: list[CitationReference] | None = None

    def flush() -> None:
        nonlocal current
        if current:
            references.extend(current)
        current = None

    for line in (raw_output or "").splitlines():
        header_match = CITATION_HEADER_RE.match(line)
        if header_match is not None and header_match.group("marker") is not None:
            # A new citation block starts; preserve an incomplete previous
            # block, matching the historical pipeline behavior.
            flush()
            marker = header_match.group("marker")
            style = "cjk" if "【" in marker else "ascii"
            current = [
                CitationReference(citation_id=citation_id, style=style)
                for citation_id in parse_citation_ids(marker)
            ]
            continue

        phrase_match = PHRASE_LABEL_RE.match(line)
        if phrase_match is not None and current is not None:
            phrase = phrase_match.group("phrase").strip()
            if phrase_match.group("kind") == "START":
                for reference in current:
                    reference.start_phrase = phrase
            else:
                for reference in current:
                    reference.end_phrase = phrase

            if all(ref.start_phrase and ref.end_phrase for ref in current):
                flush()

    flush()
    return references


def build_citation_references(
    raw_output: str,
    answer: str | None = None,
) -> list[CitationReference]:
    """Combine protocol blocks with IDs actually used in the final answer.

    A model may list phrases in one bracket style and use the other style in
    the answer.  IDs present only in the answer are retained as references so
    the evidence consumer can still resolve and highlight them.
    """
    if answer is None:
        answer, _ = extract_final_answer(raw_output, require_marker=False)

    references = parse_citation_protocol(raw_output)
    known_ids = {ref.citation_id for ref in references if ref.citation_id is not None}
    for citation_id in find_citation_ids(answer):
        if citation_id not in known_ids:
            style = "cjk" if f"【{citation_id}】" in answer else "ascii"
            references.append(CitationReference(citation_id=citation_id, style=style))
            known_ids.add(citation_id)

    return references


def render_citation_links(
    text: str,
    *,
    link_class: str = "citation",
    id_prefix: str = "mark-",
    preserve_label_style: bool = True,
) -> str:
    """Replace every supported citation marker with a clickable anchor.

    The anchor's ``id`` uses the canonical evidence-mark ID (``mark-<n>``),
    while ``data-citation-id`` keeps the numeric evidence identity.  The
    original bracket style is retained in the visible label when requested.
    """
    if not text:
        return ""

    def replace_match(match: re.Match[str]) -> str:
        marker = next(iter_citation_markers(match.group(0)))
        citation_id = marker.citation_id
        if preserve_label_style and marker.style == "cjk":
            label = f"【{citation_id}】"
        else:
            label = f"[{citation_id}]"

        return (
            "<a href='#' "
            f"class='{link_class}' "
            f"id='{id_prefix}{citation_id}' "
            f"data-citation-id='{citation_id}' "
            f"data-citation-style='{marker.style}'>"
            f"{label}</a>"
        )

    # Replace whole merged markers at once; the regex callback receives the
    # complete token and iter_citation_markers expands its first ID.  For
    # merged tokens we instead use a dedicated substitution below so each ID
    # gets its own anchor.
    def replace_marker_token(match: re.Match[str]) -> str:
        token = match.group(0)
        markers = list(iter_citation_markers(token))
        if len(markers) <= 1:
            return replace_match(match)

        rendered: list[str] = []
        for marker in markers:
            label = (
                f"【{marker.citation_id}】"
                if marker.style == "cjk" and preserve_label_style
                else f"[{marker.citation_id}]"
            )
            rendered.append(
                "<a href='#' "
                f"class='{link_class}' "
                f"id='{id_prefix}{marker.citation_id}' "
                f"data-citation-id='{marker.citation_id}' "
                f"data-citation-style='{marker.style}'>"
                f"{label}</a>"
            )
        return "".join(rendered)

    return CITATION_MARKER_RE.sub(replace_marker_token, text)


def citation_anchor_ids(html_text: str) -> list[int]:
    """Extract canonical citation IDs from rendered answer HTML."""
    return [
        int(value)
        for value in re.findall(
            r"class=['\"]citation['\"][^>]*data-citation-id=['\"](\d+)['\"]",
            html_text or "",
        )
    ]
