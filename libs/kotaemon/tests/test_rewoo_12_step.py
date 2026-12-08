from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from kotaemon.agents.rewoo.agent import RewooAgent
from kotaemon.agents.tools.llm import LLMTool


def _twelve_step_plan() -> str:
    lines: list[str] = []
    for index in range(1, 13):
        lines.append(f"#Plan{index}: Complete dependent verification {index}")
        if index <= 9:
            call = f"SearchDoc[distinct-query-{index} {{{{TEMPLATE_{index}}}}}]"
        elif index == 10:
            references = ", ".join(f"#E{number}" for number in range(1, 10))
            call = f"llm[Synthesize {references} for evidence #E10]"
        elif index == 11:
            call = "llm[Cross-check #E10 with #E9 and #E1]"
        else:
            call = "llm[Final conclusion from #E10, #E11 and #E12]"
        lines.append(f"#E{index}: {call}")
    return "\n".join(lines)


def test_parse_twelve_evidence_plan_with_two_digit_ids() -> None:
    evidences, levels = RewooAgent._parse_planner_evidences(  # type: ignore[arg-type]
        None, _twelve_step_plan()
    )

    assert list(evidences) == [f"#E{index}" for index in range(1, 13)]
    assert evidences["#E10"].startswith("llm[")
    assert evidences["#E12"].endswith("]")
    assert levels[0] == [f"#E{index}" for index in range(1, 10)]
    assert [evidence for level in levels for evidence in level] == [
        f"#E{index}" for index in range(1, 13)
    ]
    assert levels[-3:] == [["#E10"], ["#E11"], ["#E12"]]


def test_evidence_variable_substitution_uses_exact_ids() -> None:
    resolved = RewooAgent._resolve_evidence_variables(
        "Combine #E1, #E10 and #E100",
        {"#E1": "ONE", "#E10": "TEN", "#E100": "HUNDRED"},
    )

    assert resolved == "Combine ONE, TEN and HUNDRED"


class _InstrumentedSearchTool:
    name = "SearchDoc"

    def __init__(self, delay: float = 0.02) -> None:
        self.delay = delay
        self.calls: list[str] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def __call__(self, query: str) -> str:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
            self.calls.append(query)
        return f"RAW_EVIDENCE::{query}"


def test_nine_independent_queries_run_once_with_four_way_capacity() -> None:
    tool = _InstrumentedSearchTool()
    output = SimpleNamespace(
        panel_print=lambda *args, **kwargs: None,
        update_status=lambda *args, **kwargs: None,
        done=lambda *args, **kwargs: None,
    )
    agent = SimpleNamespace(
        max_worker_concurrency=4,
        plugins=[tool],
    )
    agent._trim_evidence = lambda evidence: evidence
    agent._resolve_evidence_variables = (
        RewooAgent._resolve_evidence_variables  # type: ignore[attr-defined]
    )
    agent._find_plugin = lambda name: next(
        plugin for plugin in agent.plugins if plugin.name == name
    )

    def run_plugin(*args):
        return RewooAgent._run_plugin(agent, *args)  # type: ignore[arg-type]

    agent._run_plugin = run_plugin  # type: ignore[attr-defined]

    evidences = {
        f"#E{index}": f"SearchDoc[distinct-query-{index} {{{{TEMPLATE_{index}}}}}]"
        for index in range(1, 10)
    }
    worker_evidences, _, _ = RewooAgent._get_worker_evidence(  # type: ignore[arg-type]
        agent, evidences, [list(evidences)], output
    )

    expected_queries = [
        f"distinct-query-{index} {{{{TEMPLATE_{index}}}}}" for index in range(1, 10)
    ]
    assert sorted(tool.calls) == sorted(expected_queries)
    assert len(tool.calls) == 9
    assert len(set(tool.calls)) == 9
    assert tool.max_active <= 4
    assert set(worker_evidences) == set(evidences)
    for index, query in enumerate(expected_queries, start=1):
        assert worker_evidences[f"#E{index}"] == f"RAW_EVIDENCE::{query}"


class _FakeLLM:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, prompt: str) -> SimpleNamespace:
        self.calls.append(prompt)
        return SimpleNamespace(text=f"REAL_LLM_FACT::{prompt}")


class _ScriptedPlanner:
    def __init__(self, text: str) -> None:
        self.text = text

    def __call__(self, instruction: str) -> "_ScriptedPlanner":
        return self


class _ScriptedSolver:
    def __init__(self, text: str) -> None:
        self.text = text
        self.worker_logs: list[str] = []

    def __call__(self, instruction: str, worker_log: str) -> SimpleNamespace:
        self.worker_logs.append(worker_log)
        return SimpleNamespace(text=self.text)


class _StringLLMTool:
    name = "llm"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, query: str) -> str:
        self.calls.append(query)
        return f"LLM_FACT::{query}"


def test_full_twelve_step_dag_run_keeps_dependencies_and_facts() -> None:
    search_tool = _InstrumentedSearchTool(delay=0.005)
    llm_tool = _StringLLMTool()
    solver = _ScriptedSolver("FINAL_ANSWER_COMPLETE")

    agent = object.__new__(RewooAgent)
    agent.max_worker_concurrency = 4
    agent.trim_func = lambda documents: documents
    agent.plugins = [search_tool, llm_tool]
    agent.planner = _ScriptedPlanner(_twelve_step_plan())
    agent.solver = solver

    result = agent.run("Answer the twelve-step verification question")

    assert result.status == "finished", getattr(result, "error", None)
    assert result.text == "FINAL_ANSWER_COMPLETE"
    assert len(search_tool.calls) == 9
    assert len(set(search_tool.calls)) == 9
    assert search_tool.max_active <= 4
    assert len(llm_tool.calls) == 3

    worker_log = solver.worker_logs[0]
    assert all(f"#E{index}:" in worker_log for index in range(1, 13))
    assert all(f"{{{{TEMPLATE_{index}}}}}" in worker_log for index in range(1, 10))
    assert "No evidence found" not in worker_log
    assert llm_tool.calls[0].startswith("Synthesize RAW_EVIDENCE::distinct-query-1")
    assert "LLM_FACT::Synthesize RAW_EVIDENCE::distinct-query-1" in llm_tool.calls[1]
    assert "LLM_FACT::Cross-check LLM_FACT::Synthesize" in llm_tool.calls[2]


def test_llm_tool_real_mode_calls_selected_model_and_dummy_mode_does_not() -> None:
    llm = _FakeLLM()
    real_tool = object.__new__(LLMTool)
    real_tool.dummy_mode = False
    real_tool.llm = llm

    assert real_tool._run_tool("saved LLM query") == (
        "REAL_LLM_FACT::saved LLM query"
    )
    assert llm.calls == ["saved LLM query"]

    dummy_tool = object.__new__(LLMTool)
    dummy_tool.dummy_mode = True
    dummy_tool.llm = llm

    assert dummy_tool._run_tool("public demo query") == "<->"
    assert llm.calls == ["saved LLM query"]
