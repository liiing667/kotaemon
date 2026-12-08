from __future__ import annotations

from html.parser import HTMLParser
from types import SimpleNamespace

from ktem.reasoning.rewoo import RewooAgentPipeline


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)


def _visible_text(html_content: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(html_content)
    return parser.text()


def _worker_log() -> str:
    lines: list[str] = []
    for index in range(1, 13):
        placeholder = f"{{TEMPLATE_PLACEHOLDER_{index}}}"
        lines.append(
            f"#Plan{index}: Preserve ordinary template placeholder {placeholder}"
        )
        lines.append(f"#Action: SearchDoc[query-{index} {placeholder}]")
        lines.append(
            f"#E{index}: Raw evidence fact {index} with {placeholder} and "
            f"unique-marker-{index}"
        )
    return "\n".join(lines) + "\n"


def test_rewoo_evidence_panel_and_citations_preserve_raw_placeholders() -> None:
    worker_log = _worker_log()
    pipeline = object.__new__(RewooAgentPipeline)

    progress_document = pipeline.format_info_panel_evidence(worker_log)
    assert progress_document is not None
    progress_text = _visible_text(progress_document.content)

    for index in range(1, 13):
        placeholder = f"{{TEMPLATE_PLACEHOLDER_{index}}}"
        assert placeholder in progress_text
        assert f"unique-marker-{index}" in progress_text
        assert f"#E{index}" in progress_text

    answer = SimpleNamespace(
        metadata={"worker_log": worker_log, "citation": None}
    )
    citation_documents = pipeline.prepare_citation(answer)
    assert len(citation_documents) == 12

    final_panel_text = _visible_text(
        "".join(document.content for document in citation_documents)
    )
    for index in range(1, 13):
        placeholder = f"{{TEMPLATE_PLACEHOLDER_{index}}}"
        assert placeholder in final_panel_text
        assert f"Raw evidence fact {index}" in final_panel_text
        assert f"unique-marker-{index}" in final_panel_text


class _FakeStreamAgent:
    def __init__(self, worker_log: str) -> None:
        self.worker_log = worker_log

    def stream(self, instruction: str, use_citation: bool = False):
        yield SimpleNamespace(
            text="",
            intermediate_steps=[
                {"planner_log": "#Plan1: plan\n#E1: SearchDoc[query-1]"}
            ],
        )
        yield SimpleNamespace(
            text="",
            intermediate_steps=[{"worker_log": self.worker_log}],
        )
        for chunk in ("Final ", "answer ", "complete"):
            yield SimpleNamespace(text=chunk, intermediate_steps=None)
        return SimpleNamespace(
            text="",
            metadata={"worker_log": self.worker_log, "citation": None},
        )


def test_rewoo_pipeline_stream_remains_consumerable() -> None:
    worker_log = _worker_log()
    pipeline = object.__new__(RewooAgentPipeline)
    pipeline.use_rewrite = False
    pipeline.enable_citation = False
    pipeline.agent = _FakeStreamAgent(worker_log)

    chat_text = ""
    info_html = ""
    channels: list[str] = []
    chat_chunks = 0
    saw_reset_marker = False

    for document in pipeline.stream("Run twelve steps", "conversation-1", []):
        channels.append(document.channel)
        if document.channel == "chat" and document.content:
            chat_text += document.content
            chat_chunks += 1
        elif document.channel == "info":
            if document.content is None:
                info_html = ""
                saw_reset_marker = True
            else:
                info_html += document.content

    assert chat_text == "Final answer complete"
    assert chat_chunks == 3
    assert saw_reset_marker is True
    assert channels.count("chat") == 3
    # planner progress + worker progress + reset marker + twelve final panels
    assert channels.count("info") == 15

    visible_text = _visible_text(info_html)
    for index in range(1, 13):
        placeholder = f"{{TEMPLATE_PLACEHOLDER_{index}}}"
        assert placeholder in visible_text
        assert f"Raw evidence fact {index}" in visible_text
