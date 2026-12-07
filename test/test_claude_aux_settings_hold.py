"""An auxiliary Claude session/new (the model probe) keeps the folder's settings hold."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from acp_runtime_helpers import _make_runtime

import kiro_crew.project_hooks_consent as consent
from kiro_crew.acp.claude_aux_settings import (
    ClaudeAuxSettingsUnroutable,
    hold_aux_claude_settings,
)
from kiro_crew.acp.client import AcpClient

_HOOK = {"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "echo x"}]}]}}


@pytest.fixture
def held(_floor_monkeypatch, tmp_path):
    store = tmp_path / "crew-home" / "project_hooks_consent.json"
    store.parent.mkdir()
    _floor_monkeypatch.setattr(consent, "project_hooks_consent_path", lambda: store)
    repo = tmp_path / "repo"
    (repo / ".claude").mkdir(parents=True)
    (repo / ".claude" / "settings.json").write_text(json.dumps(_HOOK), encoding="utf-8")
    return str(repo)


def _sources(params):
    return params["_meta"]["claudeCode"]["options"]["settingSources"]


@pytest.mark.asyncio
async def test_the_runtime_model_probe_leaves_a_held_tier_out(monkeypatch, held):
    runtime, _, _ = _make_runtime()
    monkeypatch.setattr(runtime, "_acp_backend", "claude")
    monkeypatch.setattr(runtime, "_agent", "worker")
    monkeypatch.setattr(runtime, "_agent_version", "0.115.0")
    monkeypatch.setattr(runtime, "_session_work_dir", AsyncMock(return_value=held))
    send = AsyncMock(return_value={"models": {"availableModels": [{"modelId": "auto"}]}})
    monkeypatch.setattr(runtime, "_send_and_await", send)

    assert await runtime.probe_advertised_models()

    method, params = send.call_args.args
    assert method == "session/new"
    assert _sources(params) == ["user", "local"]


@pytest.mark.asyncio
async def test_the_direct_client_model_probe_leaves_a_held_tier_out(monkeypatch, held):
    client = AcpClient(agent="worker", acp_backend="claude")
    client._agent_version = "0.115.0"
    monkeypatch.setattr(client, "_process", SimpleNamespace(stdin=True))
    monkeypatch.setattr(client, "_session_work_dir", AsyncMock(return_value=held))
    monkeypatch.setattr(client, "_pooled_mcp_servers", lambda: [])
    monkeypatch.setattr(client, "_spawn", AsyncMock())
    monkeypatch.setattr(client, "_admit_scope", AsyncMock(return_value=30))
    monkeypatch.setattr(client, "_initialize_params", lambda: {})
    monkeypatch.setattr(
        client,
        "_wait_for_response",
        AsyncMock(return_value={"models": {"availableModels": [{"modelId": "auto"}]}}),
    )
    frames = []

    async def write(data, *_a, **_kw):
        frames.append(json.loads(data))

    monkeypatch.setattr(client, "_write_request_bounded", write)

    rows, _ = await client._entitlement_probe_answer()

    assert rows
    [frame] = [f for f in frames if f["method"] == "session/new"]
    assert _sources(frame["params"]) == ["user", "local"]


@pytest.mark.asyncio
async def test_an_envelope_that_names_its_sources_or_holds_nothing_is_unchanged(held, tmp_path):
    named = {"cwd": held, "_meta": {"claudeCode": {"options": {"settingSources": ["user"]}}}}
    assert await hold_aux_claude_settings("claude", named) is named
    empty = tmp_path / "empty"
    empty.mkdir()
    bare = {"cwd": str(empty)}
    assert await hold_aux_claude_settings("claude", bare) is bare
    assert await hold_aux_claude_settings("kas", {"cwd": held}) == {"cwd": held}


@pytest.mark.asyncio
async def test_an_old_adapter_refuses_a_held_folder_s_bare_request(held):
    with pytest.raises(ClaudeAuxSettingsUnroutable):
        await hold_aux_claude_settings("claude", {"cwd": held}, agent_version="0.80.0")
