"""Tests for reasoning tool-selection persistence across reopen / new chats.

The full Gradio settings page has heavy UI dependencies, so the merge/filter
behaviour is validated here against lightweight stand-ins that mirror the
production logic in ``ktem.pages.settings.SettingsPage``. A source guard test
ensures the real page keeps the relevant safeguards in place.
"""

from __future__ import annotations

from pathlib import Path

import pytest

MCP_TOOL_PREFIX = "[MCP] "


class _CheckboxGroup:
    """Minimal stand-in for a gradio CheckboxGroup component."""

    def __init__(self, choices):
        self.choices = list(choices)


def merge_mcp_choices(base_choices, registered_mcp):
    """Mirror of the render-time choice merge in SettingsPage.reasoning_tab."""
    merged = list(base_choices)
    for choice in registered_mcp:
        if choice not in merged:
            merged.append(choice)
    return merged


def normalize_checkbox_value(value, choices):
    """Mirror of the load-time value sanitisation in SettingsPage.load_setting."""
    # Gradio choices may be plain values or (label, value) tuples.
    available = {
        choice[1] if isinstance(choice, (tuple, list)) else choice
        for choice in choices
    }
    return [item for item in value if item in available]


def backfill_settings(defaults, saved):
    """Mirror of the missing-key backfill in SettingsPage.load_setting."""
    merged = {**defaults, **saved}
    return {key: merged[key] for key in defaults if key in merged}


def test_saved_mcp_selection_survives_reopen() -> None:
    """A saved [MCP] choice remains valid after the app re-registers servers."""
    base_choices = ["Wikipedia", "Google", "LLM", "SearchDoc"]
    registered = [f"{MCP_TOOL_PREFIX}jira", f"{MCP_TOOL_PREFIX}fetch"]
    saved_value = ["SearchDoc", f"{MCP_TOOL_PREFIX}jira"]

    choices = merge_mcp_choices(base_choices, registered)
    # Gradio would drop a value that is not in choices; the merge prevents that.
    assert f"{MCP_TOOL_PREFIX}jira" in choices
    assert normalize_checkbox_value(saved_value, choices) == saved_value


def test_deleted_mcp_server_selection_is_filtered() -> None:
    """Selections pointing at removed servers are dropped without crashing."""
    choices = ["SearchDoc", f"{MCP_TOOL_PREFIX}fetch"]
    saved_value = ["SearchDoc", f"{MCP_TOOL_PREFIX}removed"]
    assert normalize_checkbox_value(saved_value, choices) == ["SearchDoc"]


def test_tuple_choices_are_supported() -> None:
    """(label, value) Gradio choices are normalised to their stored value."""
    choices = [("Search Docs", "SearchDoc"), ("Jira", f"{MCP_TOOL_PREFIX}jira")]
    saved_value = ["SearchDoc", f"{MCP_TOOL_PREFIX}jira"]
    assert normalize_checkbox_value(saved_value, choices) == saved_value


def test_old_settings_missing_new_keys_are_backfilled() -> None:
    """Settings saved by an older version gain newly introduced keys."""
    defaults = {"reasoning.use": "ReAct", "reasoning.lang": "English", "new.key": 1}
    old_saved = {"reasoning.use": "ReWOO"}
    result = backfill_settings(defaults, old_saved)
    assert result["reasoning.use"] == "ReWOO"  # saved value wins
    assert result["reasoning.lang"] == "English"  # backfilled
    assert result["new.key"] == 1  # backfilled


def test_stale_saved_keys_are_dropped() -> None:
    """Keys that no longer exist in the schema do not leak into loaded settings."""
    defaults = {"a": 1}
    saved = {"a": 2, "obsolete": True}
    assert backfill_settings(defaults, saved) == {"a": 2}


@pytest.mark.parametrize(
    "relative_path",
    ["libs/ktem/ktem/pages/settings.py"],
)
def test_settings_page_contains_persistence_safeguards(relative_path: str) -> None:
    """Guard test: real settings page keeps merge + sanitisation + backfill."""
    repo_root = Path(__file__).resolve().parents[3]
    source = (repo_root / relative_path).read_text()
    assert "list_registered_mcp_servers" in source
    assert "model_copy" in source  # render-time choice merge
    assert "CheckboxGroup" in source  # load-time value sanitisation
    assert "{**self._settings_dict, **settings}" in source  # backfill
