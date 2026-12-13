"""Idle chats on a small machine (``rfc-small-machine-footprint.md`` section 3.4).

Part 1: ``session.timeout_secs`` ships as ``"auto"``, 900 s on a machine with 16 GiB
or less and 3600 s elsewhere, and a stored number is kept.

Part 2: at the ``critical`` posture each resource-pressure sample ends the runtime
of ONE idle chat, the one idle longest, through the idle timeout's own end path. A
chat with a running turn, children or a live process it started is never ended, nor
a Bot's own chat, nor one started in the last minute. Every host reading is injected.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kiro_crew import embeddings_settings, session_idle_clock, session_memory_guard
from kiro_crew.config import KiroCrewConfig
from kiro_crew.config import superseded_defaults as SD
from kiro_crew.config.loader import _build_session_config
from kiro_crew.dashboard import idle_chat_pressure, slot_retention
from kiro_crew.dashboard.state import _ChatSlot
from kiro_crew.resource_status import (
    POSTURE_AMPLE,
    POSTURE_CRITICAL,
    POSTURE_TIGHT,
    ResourceStatus,
)
from kiro_crew.session import SessionManager
from kiro_crew.session_idle_clock import (
    LARGE_HOST_SESSION_TIMEOUT_SECS,
    SMALL_HOST_SESSION_TIMEOUT_SECS,
    session_timeout_secs,
)
from kiro_crew.session_idle_pressure import end_idle_for_memory

# ── Part 1: the "auto" timeout ──


@pytest.mark.parametrize(("small", "expected"), [(True, 900), (False, 3600)])
def test_auto_resolves_by_machine_size(monkeypatch, small, expected):
    monkeypatch.setattr(embeddings_settings, "small_memory_host", lambda: small)
    assert session_timeout_secs("auto") == expected
    # The shipped default is "auto", so a fresh config resolves the same way.
    assert session_timeout_secs(KiroCrewConfig().session.timeout_secs) == expected
    assert (SMALL_HOST_SESSION_TIMEOUT_SECS, LARGE_HOST_SESSION_TIMEOUT_SECS) == (900, 3600)


@pytest.mark.parametrize("stored", [0, 120, 3600, 86400])
def test_a_stored_number_is_kept_on_any_machine(monkeypatch, stored):
    for small in (True, False):
        monkeypatch.setattr(embeddings_settings, "small_memory_host", lambda small=small: small)
        built = _build_session_config({"timeout_secs": stored})
        assert built.timeout_secs == stored
        assert session_timeout_secs(built.timeout_secs) == stored


@pytest.mark.parametrize("raw", [None, "auto", "AUTO", "soon", True])
def test_the_loader_reads_auto_and_junk_as_auto(raw):
    data = {} if raw is None else {"timeout_secs": raw}
    assert _build_session_config(data).timeout_secs == "auto"


def test_a_stored_number_out_of_range_is_clamped():
    assert _build_session_config({"timeout_secs": 999_999_999}).timeout_secs == 86400


def test_the_idle_sweep_uses_the_resolved_timeout(monkeypatch):
    monkeypatch.setattr(embeddings_settings, "small_memory_host", lambda: True)
    manager = SessionManager(KiroCrewConfig(), provider_factory=lambda **_kw: AsyncMock())
    cleanup = manager._cleanup_boundary()
    cleanup._adopt_idle_policy()
    assert cleanup.state.idle_sweep_enabled is True
    assert cleanup.state.idle_timeout == 900


@pytest.mark.parametrize(("small", "reported"), [(True, True), (False, False)])
def test_a_stored_3600_is_reported_only_on_a_small_machine(monkeypatch, small, reported):
    monkeypatch.setattr(embeddings_settings, "small_memory_host", lambda: small)
    (row,) = [e for e in SD.SUPERSEDED_DEFAULTS if e.dotted_key == "session.timeout_secs"]
    assert (row.old_default, row.new_default, row.auto_adopt) == (3600, "auto", False)
    assert row.applies is not None and row.applies({}) is reported


# ── Part 2: the end under critical memory ──

OLD, MIDDLE, NEW = "dashboard:t-old", "dashboard:t-middle", "dashboard:t-new"


def _provider_factory():
    def factory(session_key=None, agent=None, channel_id=None, **kwargs):
        provider = AsyncMock()
        provider.context_usage_pct = lambda: 0.0
        provider.has_active_turn = lambda: False
        provider.background_launch = lambda: None
        return provider

    return factory


async def _manager_with(*keys: str) -> SessionManager:
    """A manager with one released session per key, idle longest first in *keys* order."""
    manager = SessionManager(KiroCrewConfig(), provider_factory=_provider_factory())
    now_mono, now_wall = time.monotonic(), time.time()
    for age, key in zip(range(len(keys), 0, -1), keys):
        await manager.get_or_create(key)
        manager.release(key)
        session = manager._sessions[key]
        session.last_used = now_mono - 600 * age
        session.created_at = now_wall - 3600
    return manager


def _state(manager: SessionManager, *keys: str) -> SimpleNamespace:
    slots = {}
    for key in keys:
        name = key.split(":", 1)[1]
        slots[name] = _ChatSlot(name)
    return SimpleNamespace(_slots=slots, sessions=manager, _foreground_slots={})


@pytest.fixture
def host(monkeypatch):
    """Pin every host read: one runtime per session, no tool trees, no loops, no workers."""
    pins = SimpleNamespace(tenants={}, with_tools=set(), looped=set(), workers=set())

    async def _inputs(manager):
        tenants = pins.tenants or {1000 + i: [key] for i, key in enumerate(list(manager._sessions))}
        return SimpleNamespace(
            runtimes={pid: keys[0] for pid, keys in tenants.items()},
            protected=frozenset(tenants),
            spawned={pid: "start" for pid in tenants},
            tenants=tenants,
        )

    def _trees(runtimes, protected, spawned):
        return frozenset(runtimes), frozenset(pins.with_tools)

    monkeypatch.setattr(session_memory_guard, "guard_inputs", _inputs)
    monkeypatch.setattr(idle_chat_pressure, "_runtimes_with_tools", _trees)
    monkeypatch.setattr(slot_retention, "live_loop_slot_keys", lambda: pins.looped)
    monkeypatch.setattr(idle_chat_pressure, "_chats_with_open_workers", lambda _s: pins.workers)
    return pins


class TestOnePerSampleOldestFirst:
    @pytest.mark.asyncio
    async def test_each_call_ends_the_chat_idle_longest_and_only_it(self, host):
        manager = await _manager_with(OLD, MIDDLE, NEW)
        state = _state(manager, OLD, MIDDLE, NEW)

        assert await idle_chat_pressure.end_one_idle_chat(state) == [OLD]
        assert set(manager._sessions) == {MIDDLE, NEW}
        assert await idle_chat_pressure.end_one_idle_chat(state) == [MIDDLE]
        assert await idle_chat_pressure.end_one_idle_chat(state) == [NEW]
        assert await idle_chat_pressure.end_one_idle_chat(state) == []
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_the_ended_chat_keeps_its_conversation_mapping(self, host):
        manager = await _manager_with(OLD)
        expired: list[str] = []
        manager.on_session_expire = expired.append
        told: list[str] = []
        manager.on_idle_expired = told.append

        assert await idle_chat_pressure.end_one_idle_chat(_state(manager, OLD)) == [OLD]
        # The idle timeout's end: the transcript is consolidated, not destroyed, and
        # nothing is shown to the person.
        assert expired == [OLD]
        assert told == []
        await manager.close_all()


class TestNeverEnded:
    @pytest.mark.asyncio
    async def test_a_running_turn_is_never_ended(self, host):
        manager = await _manager_with(OLD, NEW)
        state = _state(manager, OLD, NEW)
        await manager._sessions[OLD].semaphore.acquire()
        try:
            assert await idle_chat_pressure.end_one_idle_chat(state) == [NEW]
            assert OLD in manager._sessions
        finally:
            manager._sessions[OLD].semaphore.release()
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_a_slot_with_a_turn_running_is_never_ended(self, host):
        manager = await _manager_with(OLD, NEW)
        state = _state(manager, OLD, NEW)
        state._slots["t-old"]._turn_admission_reserved = True
        assert await idle_chat_pressure.end_one_idle_chat(state) == [NEW]
        assert OLD in manager._sessions
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_a_provider_turn_is_never_ended(self, host):
        manager = await _manager_with(OLD)
        manager._sessions[OLD].provider.has_active_turn = lambda: True
        assert await idle_chat_pressure.end_one_idle_chat(_state(manager, OLD)) == []
        assert OLD in manager._sessions
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_a_chat_with_sub_agents_is_never_ended(self, host):
        manager = await _manager_with(OLD, NEW)
        manager._has_attached_subagents = lambda key: key == OLD
        state = _state(manager, OLD, NEW)
        # The oldest one is kept by the probe, so the next idle one is the one end.
        assert await idle_chat_pressure.end_one_idle_chat(state) == [NEW]
        assert OLD in manager._sessions
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_a_chat_with_an_open_worker_is_never_ended(self, host):
        host.workers = {"t-old"}
        manager = await _manager_with(OLD, NEW)
        assert await idle_chat_pressure.end_one_idle_chat(_state(manager, OLD, NEW)) == [NEW]
        assert OLD in manager._sessions
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_a_chat_with_a_live_process_it_started_is_never_ended(self, host):
        manager = await _manager_with(OLD, NEW)
        host.tenants = {1000: [OLD], 1001: [NEW]}
        host.with_tools = {1000}
        assert await idle_chat_pressure.end_one_idle_chat(_state(manager, OLD, NEW)) == [NEW]
        assert OLD in manager._sessions
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_a_chat_a_monitor_or_loop_drives_is_never_ended(self, host):
        host.looped = {"t-old"}
        manager = await _manager_with(OLD, NEW)
        assert await idle_chat_pressure.end_one_idle_chat(_state(manager, OLD, NEW)) == [NEW]
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_a_harness_background_launch_is_never_ended(self, host):
        manager = await _manager_with(OLD)
        manager._sessions[OLD].provider.background_launch = lambda: (7200.0, "npm run dev")
        assert await idle_chat_pressure.end_one_idle_chat(_state(manager, OLD)) == []
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_a_bots_own_chat_is_never_ended(self, host, monkeypatch):
        manager = await _manager_with(OLD, NEW)
        state = _state(manager, OLD, NEW)
        monkeypatch.setattr(idle_chat_pressure, "_is_bots_own", lambda slot: slot.key == "t-old")
        assert await idle_chat_pressure.end_one_idle_chat(state) == [NEW]
        assert OLD in manager._sessions
        await manager.close_all()

    def test_a_bot_thread_slot_reads_as_a_bots_own(self):
        assert idle_chat_pressure._is_bots_own(_ChatSlot("member-alex")) is True
        assert idle_chat_pressure._is_bots_own(_ChatSlot("chat-1-1790000000")) is False

    @pytest.mark.asyncio
    async def test_a_runtime_started_in_the_last_minute_is_never_ended(self, host):
        manager = await _manager_with(OLD, NEW)
        manager._sessions[OLD].created_at = time.time() - 30
        assert await idle_chat_pressure.end_one_idle_chat(_state(manager, OLD, NEW)) == [NEW]
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_a_chat_in_the_foreground_is_never_ended(self, host):
        manager = await _manager_with(OLD, NEW)
        state = _state(manager, OLD, NEW)
        state._foreground_slots = {1: "t-old"}
        assert await idle_chat_pressure.end_one_idle_chat(state) == [NEW]
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_a_session_with_no_open_chat_is_never_ended(self, host):
        manager = await _manager_with("cron:job-1", NEW)
        assert await idle_chat_pressure.end_one_idle_chat(_state(manager, NEW)) == [NEW]
        assert "cron:job-1" in manager._sessions
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_nothing_is_ended_when_the_host_cannot_see_processes(self, host, monkeypatch):
        monkeypatch.setattr(idle_chat_pressure, "_runtimes_with_tools", lambda *_a: None)
        manager = await _manager_with(OLD)
        assert await idle_chat_pressure.end_one_idle_chat(_state(manager, OLD)) == []
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_nothing_is_ended_while_the_workers_are_unknown(self, host, monkeypatch):
        monkeypatch.setattr(idle_chat_pressure, "_chats_with_open_workers", lambda _s: None)
        manager = await _manager_with(OLD)
        assert await idle_chat_pressure.end_one_idle_chat(_state(manager, OLD)) == []
        await manager.close_all()


class TestSharedRuntime:
    @pytest.mark.asyncio
    async def test_a_shared_runtime_is_ended_only_when_every_chat_on_it_qualifies(self, host):
        manager = await _manager_with(OLD, MIDDLE, NEW)
        host.tenants = {1000: [OLD, MIDDLE], 1001: [NEW]}
        state = _state(manager, OLD, MIDDLE, NEW)
        state._slots["t-middle"]._turn_admission_reserved = True
        # OLD is the oldest, but its runtime also serves MIDDLE, which is busy.
        assert await idle_chat_pressure.end_one_idle_chat(state) == [NEW]
        assert {OLD, MIDDLE} <= set(manager._sessions)

        state._slots["t-middle"]._turn_admission_reserved = False
        assert await idle_chat_pressure.end_one_idle_chat(state) == [OLD, MIDDLE]
        assert not manager._sessions
        await manager.close_all()


class TestEndPath:
    @pytest.mark.asyncio
    async def test_a_turn_that_starts_during_the_probe_keeps_the_session(self):
        manager = await _manager_with(OLD)
        session = manager._sessions[OLD]

        async def _probe(key):
            await session.semaphore.acquire()  # a turn takes the session meanwhile
            return False

        manager._has_attached_subagents = _probe
        cleanup = manager._cleanup_boundary()
        assert await end_idle_for_memory(cleanup, OLD, session, idle_secs=600) is False
        assert manager._sessions.get(OLD) is session
        session.semaphore.release()
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_an_unclaimed_pre_warm_is_left_to_the_pre_warm_trim(self):
        manager = await _manager_with(OLD)
        session = manager._sessions[OLD]
        session.first_turn = type(session.first_turn).FRESH
        cleanup = manager._cleanup_boundary()
        assert await end_idle_for_memory(cleanup, OLD, session, idle_secs=600) is False
        await manager.close_all()

    @pytest.mark.asyncio
    async def test_an_injection_in_flight_keeps_the_session(self):
        manager = await _manager_with(OLD)
        manager._has_pending_injection = lambda key: True
        cleanup = manager._cleanup_boundary()
        session = manager._sessions[OLD]
        assert await end_idle_for_memory(cleanup, OLD, session, idle_secs=600) is False
        await manager.close_all()


def _status(posture: str) -> ResourceStatus:
    return ResourceStatus(
        available_gb={POSTURE_CRITICAL: 1.5, POSTURE_TIGHT: 3.0, POSTURE_AMPLE: 40.0}[posture],
        cpu_count=8,
        load_per_cpu=0.5,
        posture=posture,
        pressure_gb=4.0,
        critical_gb=2.0,
    )


class TestTheSampleHook:
    @pytest.mark.asyncio
    async def test_only_a_critical_sample_starts_an_end_and_one_at_a_time(self, monkeypatch):
        calls: list[str] = []
        gate = asyncio.Event()

        async def _end_one(state):
            calls.append("end")
            await gate.wait()
            return []

        monkeypatch.setattr(idle_chat_pressure, "end_one_idle_chat", _end_one)
        notifier = SimpleNamespace(idle_chat_pressure=None)
        state = SimpleNamespace(resource_pressure_notifier=notifier, sessions=object())
        idle_chat_pressure.wire_idle_chat_pressure(state)

        assert notifier.idle_chat_pressure(_status(POSTURE_AMPLE)) is None
        assert notifier.idle_chat_pressure(_status(POSTURE_TIGHT)) is None
        task = notifier.idle_chat_pressure(_status(POSTURE_CRITICAL))
        assert task is not None
        # A second critical sample while the first end runs starts nothing.
        assert notifier.idle_chat_pressure(_status(POSTURE_CRITICAL)) is None
        gate.set()
        await task
        assert calls == ["end"]
        # Once the posture has left critical, samples end nothing more.
        assert notifier.idle_chat_pressure(_status(POSTURE_TIGHT)) is None
        assert calls == ["end"]

    @pytest.mark.asyncio
    async def test_the_ends_stop_when_the_posture_leaves_critical(self, host, monkeypatch):
        manager = await _manager_with(OLD, MIDDLE, NEW)
        notifier = SimpleNamespace(idle_chat_pressure=None)
        state = _state(manager, OLD, MIDDLE, NEW)
        state.resource_pressure_notifier = notifier
        idle_chat_pressure.wire_idle_chat_pressure(state)

        await notifier.idle_chat_pressure(_status(POSTURE_CRITICAL))
        assert set(manager._sessions) == {MIDDLE, NEW}
        for posture in (POSTURE_TIGHT, POSTURE_AMPLE):
            assert notifier.idle_chat_pressure(_status(posture)) is None
        assert set(manager._sessions) == {MIDDLE, NEW}
        await manager.close_all()


def test_the_tool_tree_scan_marks_a_runtime_with_a_shell_job(monkeypatch):
    """The guard's own walk: a shell the agent started counts, an MCP server does not."""
    children = {100: [101], 101: [102], 200: [201]}
    cmdlines = {
        100: b"kiro-cli\x00acp",
        101: b"bash\x00-c\x00npm run dev",
        102: b"node\x00server.js",
        200: b"kiro-cli\x00acp",
        201: b"npx\x00-y\x00@modelcontextprotocol/server-filesystem",
    }
    view = session_memory_guard.ProcessView(
        children=lambda pid: list(children.get(pid, ())),
        cmdline=lambda pid: cmdlines.get(pid, b""),
        rss_mb=lambda pid: 10.0,
        start_id=lambda pid: f"s{pid}",
        leftovers=lambda pid: [],
        is_shell_tool=lambda pid: pid == 101,
    )
    monkeypatch.setattr(session_memory_guard, "host_view", lambda: view)
    walked, with_tools = idle_chat_pressure._runtimes_with_tools(
        {100: "dashboard:a", 200: "dashboard:b", 300: "dashboard:c"},
        frozenset({100, 200, 300}),
        {100: "s100", 200: "s200", 300: "other"},
    )
    # 300's pid now names another process, so it is not walked and never ended.
    assert walked == frozenset({100, 200})
    assert with_tools == frozenset({100})


def test_session_idle_clock_names_the_shipped_value():
    assert session_idle_clock.session_timeout_secs(7) == 7
