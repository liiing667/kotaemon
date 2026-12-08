import importlib.util
import sys
from pathlib import Path

import pytest

QA_DIR = Path(__file__).resolve().parents[1] / "kotaemon" / "indices" / "qa"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, QA_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


citation_format = _load_module(
    "kotaemon_citation_format_under_test", "citation_format.py"
)
evidence_budget = _load_module(
    "kotaemon_evidence_budget_under_test", "evidence_budget.py"
)


MIXED_PROTOCOL = """CITATION LIST

CITATION[1]

START_PHRASE: Known as fixed-size chunking, the traditional
END_PHRASE: preserves literal marker <|endoftext|> safely.

CITATION【2】

START_PHRASE: Fixed-size Chunker This is our baseline chunker
END_PHRASE: with stable boundaries and clickable citations.

FINAL ANSWER
Alpha fact uses [1]. Beta fact uses 【2】. Mixed [1] and 【2】 together.
The literal marker <|endoftext|> is ordinary source text.
"""

EXPECTED_ANSWER = (
    "Alpha fact uses [1]. Beta fact uses 【2】. Mixed [1] and 【2】 together.\n"
    "The literal marker <|endoftext|> is ordinary source text."
)


def test_extract_complete_answer_from_one_shot_response():
    answer, found = citation_format.extract_final_answer(MIXED_PROTOCOL)

    assert found is True
    assert answer == EXPECTED_ANSWER


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 16, 64, 10_000])
def test_stream_parser_is_independent_of_chunk_boundaries(chunk_size):
    parser = citation_format.FinalAnswerStreamParser()
    deltas = []

    for start in range(0, len(MIXED_PROTOCOL), chunk_size):
        delta = parser.feed(MIXED_PROTOCOL[start : start + chunk_size])
        if delta:
            deltas.append(delta)

    assert parser.finish() == EXPECTED_ANSWER
    assert "".join(deltas) == EXPECTED_ANSWER


def test_mixed_citation_styles_parse_to_canonical_ids_and_phrases():
    references = citation_format.build_citation_references(MIXED_PROTOCOL)
    by_id = {ref.citation_id: ref for ref in references}

    assert set(by_id) == {1, 2}
    assert by_id[1].style == "ascii"
    assert by_id[1].start_phrase.startswith("Known as fixed-size chunking")
    assert "<|endoftext|>" in by_id[1].end_phrase
    assert by_id[2].style == "cjk"
    assert by_id[2].start_phrase.startswith("Fixed-size Chunker")


def test_render_both_citation_styles_as_clickable_canonical_links():
    rendered = citation_format.render_citation_links(EXPECTED_ANSWER)

    assert (
        "<a href='#' class='citation' id='mark-1' "
        "data-citation-id='1' data-citation-style='ascii'>[1]</a>"
    ) in rendered
    assert (
        "<a href='#' class='citation' id='mark-2' "
        "data-citation-id='2' data-citation-style='cjk'>【2】</a>"
    ) in rendered
    assert citation_format.citation_anchor_ids(rendered) == [1, 2, 1, 2]
    assert "<|endoftext|>" in rendered


def test_merged_citation_markers_become_independent_links():
    rendered = citation_format.render_citation_links("See [1, 2] and 【3，4】.")

    for citation_id, style, label in [
        (1, "ascii", "[1]"),
        (2, "ascii", "[2]"),
        (3, "cjk", "【3】"),
        (4, "cjk", "【4】"),
    ]:
        assert f"data-citation-id='{citation_id}'" in rendered
        assert f"data-citation-style='{style}'" in rendered
        assert f">{label}</a>" in rendered


def test_bounded_evidence_assembly_uses_token_budget_per_section():
    sections = ["a" * 30, "b" * 30, "c" * 30]

    evidence = evidence_budget.assemble_bounded_evidence(
        sections,
        max_tokens=10,
        token_counter=lambda text: len(text),
        truncator=lambda text, limit: text[:limit],
    )

    assert len(evidence) == 10
    assert evidence == "a" * 10


def test_bounded_evidence_keeps_fitting_sections_until_budget_exhausted():
    sections = ["abc", "def", "ghi", "jkl"]

    evidence = evidence_budget.assemble_bounded_evidence(
        sections,
        max_tokens=7,
        token_counter=lambda text: len(text),
        truncator=lambda text, limit: text[:limit],
    )

    assert evidence == "abcdefg"


def test_safe_tiktoken_encoding_requests_ordinary_special_text():
    from kotaemon.tokenization import encode_plain_text

    class FakeEncoding:
        def encode(self, text, *, allowed_special, disallowed_special):
            assert text == "prefix <|endoftext|> suffix"
            assert allowed_special == set()
            assert disallowed_special == ()
            return [1, 2, 3]

    assert encode_plain_text("prefix <|endoftext|> suffix", encoder=FakeEncoding()) == [
        1,
        2,
        3,
    ]
