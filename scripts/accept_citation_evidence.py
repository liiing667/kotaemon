#!/usr/bin/env python3
"""End-to-end acceptance check for citation streaming and evidence panels.

This script uses deterministic in-process retriever/LLM fakes, so it does not
require network access or a running model service.  It exercises the real
TxtReader, inline citation QA pipeline, citation-to-evidence matching and the
HTML evidence-panel consumer.
"""

from __future__ import annotations

import argparse
import json
import sys
import tracemalloc
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "libs" / "kotaemon"))
sys.path.insert(0, str(REPO_ROOT / "libs" / "ktem"))


LIMIT_HEAP_BYTES = 48 * 1024 * 1024
CHUNK_COUNT = 64
CHUNK_SIZE = 64 * 1024
EVIDENCE_BUDGET_TOKENS = 128
LITERAL_MARKER = "<|endoftext|>"


class FakeLLMMessage:
    def __init__(self, text: str):
        self.text = text
        self.logprobs: list[float] = []


class FakeStreamingLLM:
    """Return a complete protocol response, optionally split into chunks."""

    def __init__(self, response: str, chunks: list[str] | None = None):
        self.response = response
        self.chunks = chunks or [response]
        self.captured_prompts: list[str] = []
        self.calls = 0

    def _prompt_text(self, messages) -> str:
        parts = []
        for message in messages:
            content = getattr(message, "content", message)
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(item.get("text", ""))
        return "\n".join(parts)

    def stream(self, messages, **kwargs):
        self.calls += 1
        self.captured_prompts.append(self._prompt_text(messages))
        for chunk in self.chunks:
            yield FakeLLMMessage(chunk)

    def __call__(self, messages, **kwargs):
        self.calls += 1
        self.captured_prompts.append(self._prompt_text(messages))
        return FakeLLMMessage(self.response)


def build_protocol(specs: list[dict], answer_text: str) -> str:
    blocks = ["CITATION LIST", ""]
    for spec in specs:
        bracket_open, bracket_close = (
            ("[", "]") if spec["style"] == "ascii" else ("【", "】")
        )
        blocks.extend(
            [
                f"CITATION{bracket_open}{spec['id']}{bracket_close}",
                "",
                f"START_PHRASE: {spec['start_phrase']}",
                f"END_PHRASE: {spec['end_phrase']}",
                "",
            ]
        )
    blocks.extend(["FINAL ANSWER", answer_text])
    return "\n".join(blocks)


def drain_generator(generator):
    events = []
    while True:
        try:
            events.append(next(generator))
        except StopIteration as stop:
            return events, stop.value


def make_functional_docs():
    from kotaemon.base import RetrievedDocument

    doc1_text = (
        "Known as fixed-size chunking, the traditional method keeps sentences "
        f"together and preserves the literal marker {LITERAL_MARKER} as ordinary "
        "source text before retrieval."
    )
    doc2_text = (
        "Fixed-size Chunker This is our baseline chunker with stable boundaries "
        "and clickable citation evidence for both bracket styles."
    )
    return [
        RetrievedDocument(
            text=doc1_text,
            score=0.91,
            metadata={"file_name": "alpha.txt", "type": "text"},
        ),
        RetrievedDocument(
            text=doc2_text,
            score=0.88,
            metadata={"file_name": "beta.txt", "type": "text"},
        ),
    ]


FUNCTIONAL_SPECS = [
    {
        "id": 1,
        "style": "ascii",
        "start_phrase": "Known as fixed-size chunking, the traditional",
        "end_phrase": f"preserves the literal marker {LITERAL_MARKER} as ordinary",
    },
    {
        "id": 2,
        "style": "cjk",
        "start_phrase": "Fixed-size Chunker This is our baseline chunker",
        "end_phrase": "with stable boundaries and clickable citation evidence",
    },
]

FUNCTIONAL_ANSWER = (
    "Alpha evidence supports [1], while beta evidence supports 【2】. "
    f"Mixed markers [1] and 【2】 both resolve. Raw marker {LITERAL_MARKER} remains."
)


def run_import_check(tmp_path: Path) -> dict:
    from kotaemon.loaders.txt_loader import TxtReader

    material = tmp_path / "special-marker.txt"
    original = (
        "Imported material with literal control-token spelling: "
        f"{LITERAL_MARKER}\n"
        "The marker must be stored and forwarded unchanged.\n"
    )
    material.write_text(original, encoding="utf-8")

    documents = TxtReader().run(material)
    assert len(documents) == 1
    imported_text = documents[0].text
    assert imported_text == original
    assert LITERAL_MARKER in imported_text
    return {
        "path": str(material),
        "bytes": material.stat().st_size,
        "marker_preserved": LITERAL_MARKER in imported_text,
        "exact_roundtrip": imported_text == original,
    }


def run_functional_check() -> dict:
    from kotaemon.indices.qa.citation_qa_inline import AnswerWithInlineCitation

    docs = make_functional_docs()
    raw_one_shot = build_protocol(FUNCTIONAL_SPECS, FUNCTIONAL_ANSWER)

    def execute(response: str, chunks: list[str] | None = None):
        pipeline = AnswerWithInlineCitation()
        pipeline.system_prompt = ""
        pipeline.enable_mindmap = False
        pipeline.enable_citation_viz = False
        pipeline.use_multimodal = False
        pipeline.n_last_interactions = 0
        fake_llm = FakeStreamingLLM(response, chunks)
        pipeline.llm = fake_llm

        generator = pipeline.stream(
            question="Explain mixed citations and the literal marker",
            evidence="\n".join(doc.text for doc in docs),
            evidence_mode=0,
            history=[],
        )
        events, answer = drain_generator(generator)
        chat_html = [
            doc.content
            for doc in events
            if getattr(doc, "channel", None) == "chat" and doc.content
        ]
        rendered = chat_html[-1] if chat_html else ""
        panels_cited, panels_uncited = pipeline.prepare_citations(answer, docs)
        return {
            "answer": answer,
            "events": events,
            "rendered": rendered,
            "pipeline": pipeline,
            "fake_llm": fake_llm,
            "cited_panels": panels_cited,
            "uncited_panels": panels_uncited,
        }

    one_shot = execute(raw_one_shot)

    # Split the complete protocol at deliberately awkward boundaries.
    split_chunks = [
        raw_one_shot[:37],
        raw_one_shot[37:113],
        raw_one_shot[113:257],
        raw_one_shot[257:401],
        raw_one_shot[401:],
    ]
    chunked = execute(raw_one_shot, split_chunks)

    for label, result in [("one_shot", one_shot), ("chunked", chunked)]:
        answer = result["answer"]
        assert answer.text == FUNCTIONAL_ANSWER, (label, answer.text)
        assert LITERAL_MARKER in answer.text
        assert result["fake_llm"].captured_prompts
        assert LITERAL_MARKER in result["fake_llm"].captured_prompts[0]
        assert "data-citation-id='1'" in result["rendered"]
        assert "data-citation-id='2'" in result["rendered"]
        assert ">[1]</a>" in result["rendered"]
        assert ">【2】</a>" in result["rendered"]
        assert len(result["cited_panels"]) == 2
        assert len(result["uncited_panels"]) == 0

    panel_html = "\n".join(doc.content for doc in one_shot["cited_panels"])
    assert "id='mark-1'" in panel_html
    assert "id='mark-2'" in panel_html
    assert "Known as fixed-size chunking" in panel_html
    assert "Fixed-size Chunker" in panel_html
    assert LITERAL_MARKER in panel_html

    citations = one_shot["answer"].metadata["citation"]
    assert {item.idx for item in citations} == {1, 2}
    spans = one_shot["pipeline"].match_evidence_with_context(one_shot["answer"], docs)
    assert set(spans) == {doc.doc_id for doc in docs}
    assert {
        span["idx"] for spans_for_doc in spans.values() for span in spans_for_doc
    } == {1, 2}

    return {
        "one_shot_body_complete": one_shot["answer"].text == FUNCTIONAL_ANSWER,
        "chunked_body_complete": chunked["answer"].text == FUNCTIONAL_ANSWER,
        "ascii_citation_clickable": "data-citation-id='1'" in one_shot["rendered"],
        "cjk_citation_clickable": "data-citation-id='2'" in one_shot["rendered"],
        "evidence_marks_resolved": True,
        "marker_passed_to_model": LITERAL_MARKER
        in one_shot["fake_llm"].captured_prompts[0],
        "panel_count": len(one_shot["cited_panels"]),
    }


def make_scale_docs():
    from kotaemon.base import RetrievedDocument

    docs = []
    specs = []
    for cid in range(1, CHUNK_COUNT + 1):
        start_phrase = f"FRAGMENT_{cid:02d}_START_UNIQUE_ACCEPTANCE"
        end_phrase = f"FRAGMENT_{cid:02d}_END_UNIQUE_ACCEPTANCE"
        style = "ascii" if cid % 2 else "cjk"
        head = f"{start_phrase} {LITERAL_MARKER} "
        tail = f" {end_phrase} UNIQUE_TAIL_{cid:02d}"
        padding_len = CHUNK_SIZE - len(head) - len(tail)
        assert padding_len > 0
        text = head + ("x" * padding_len) + tail
        assert len(text) == CHUNK_SIZE
        docs.append(
            RetrievedDocument(
                text=text,
                score=0.5 + cid / 200,
                metadata={"file_name": f"fragment-{cid:02d}.txt", "type": "text"},
            )
        )
        specs.append(
            {
                "id": cid,
                "style": style,
                "start_phrase": start_phrase,
                "end_phrase": end_phrase,
            }
        )
    return docs, specs


def run_scale_scenario() -> dict:
    from kotaemon.indices.qa.citation_qa_inline import AnswerWithInlineCitation
    from kotaemon.indices.qa.evidence_budget import count_tokens
    from kotaemon.indices.qa.format_context import PrepareEvidencePipeline

    docs, specs = make_scale_docs()
    assert len(docs) == CHUNK_COUNT
    assert all(len(doc.text) == CHUNK_SIZE for doc in docs)
    assert all(LITERAL_MARKER in doc.text for doc in docs)

    evidence_document = PrepareEvidencePipeline(
        max_context_length=EVIDENCE_BUDGET_TOKENS
    )(docs)
    evidence_mode, evidence, images = evidence_document.content
    evidence_tokens = count_tokens(evidence)
    assert evidence_tokens <= EVIDENCE_BUDGET_TOKENS, evidence_tokens

    answer_markers = []
    for spec in specs:
        marker = f"[{spec['id']}]" if spec["style"] == "ascii" else f"【{spec['id']}】"
        answer_markers.append(marker)
    scale_answer = "All fragments are independently available: " + " ".join(
        answer_markers
    )
    raw_response = build_protocol(specs, scale_answer)

    pipeline = AnswerWithInlineCitation()
    pipeline.system_prompt = ""
    pipeline.enable_mindmap = False
    pipeline.enable_citation_viz = False
    pipeline.use_multimodal = False
    pipeline.n_last_interactions = 0
    fake_llm = FakeStreamingLLM(raw_response)
    pipeline.llm = fake_llm

    generator = pipeline.stream(
        question="Consume all 64 retrieved evidence fragments",
        evidence=evidence,
        evidence_mode=evidence_mode,
        history=[],
    )
    events, answer = drain_generator(generator)
    rendered = next(
        doc.content
        for doc in reversed(events)
        if getattr(doc, "channel", None) == "chat" and doc.content
    )

    assert answer.text == scale_answer
    assert rendered.count("class='citation'") == CHUNK_COUNT
    assert len(answer.metadata["citation"]) >= CHUNK_COUNT

    cited_panels, uncited_panels = pipeline.prepare_citations(answer, docs)
    assert len(cited_panels) == CHUNK_COUNT
    assert len(uncited_panels) == 0

    panel_html = [panel.content for panel in cited_panels]
    for cid in range(1, CHUNK_COUNT + 1):
        html = panel_html[cid - 1]
        assert f"id='mark-{cid}'" in html
        assert f"fragment-{cid:02d}.txt" in html
        assert f"UNIQUE_TAIL_{cid:02d}" in html
        assert LITERAL_MARKER in html

    return {
        "chunk_count": len(docs),
        "chunk_bytes_each": CHUNK_SIZE,
        "evidence_budget_tokens": EVIDENCE_BUDGET_TOKENS,
        "evidence_actual_tokens": evidence_tokens,
        "citation_anchor_count": rendered.count("class='citation'"),
        "citation_reference_count": len(answer.metadata["citation"]),
        "evidence_panel_count": len(cited_panels),
        "uncited_panel_count": len(uncited_panels),
        "all_panels_complete": True,
        "model_prompt_contains_evidence_budget_context": bool(
            fake_llm.captured_prompts and evidence[:200] in fake_llm.captured_prompts[0]
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default="artifacts/citation-acceptance.json")
    parser.add_argument("--keep-tmp", action="store_true")
    args = parser.parse_args()

    tmp_path = Path("/tmp/uid73252-citation-acceptance")
    tmp_path.mkdir(parents=True, exist_ok=True)

    report: dict = {"ok": False}
    try:
        report["import"] = run_import_check(tmp_path)
        report["functional"] = run_functional_check()

        tracemalloc.start(25)
        try:
            report["scale"] = run_scale_scenario()
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        report["scale"]["heap_current_bytes"] = current
        report["scale"]["heap_peak_bytes"] = peak
        report["scale"]["heap_peak_mib"] = round(peak / (1024 * 1024), 2)
        report["scale"]["heap_limit_mib"] = LIMIT_HEAP_BYTES // (1024 * 1024)
        report["scale"]["heap_within_limit"] = peak <= LIMIT_HEAP_BYTES
        report["ok"] = bool(
            report["import"]["marker_preserved"]
            and report["functional"]["one_shot_body_complete"]
            and report["functional"]["chunked_body_complete"]
            and report["functional"]["ascii_citation_clickable"]
            and report["functional"]["cjk_citation_clickable"]
            and report["scale"]["all_panels_complete"]
            and report["scale"]["heap_within_limit"]
        )
    except Exception as exc:
        import traceback

        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()

    report_path = REPO_ROOT / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
