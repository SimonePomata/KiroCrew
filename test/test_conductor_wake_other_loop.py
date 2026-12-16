"""A worker's report reaches a conductor whose one loop watches something else.

A session holds one loop, so a conductor that armed an hourly ``monitor_start`` on a pull
request never gets a work-ledger watch: the bind leaves the active loop alone and the
conductor's own ``watch="work-ledger"`` arm is refused beside it. The report pulls THAT
loop forward (``conductor_wake.other_loop_id``), and its tick reads the ledger before the
loop's own gate (``firing._reads_reports_for_push``). The shared ids, stubs and drivers
are in ``conductor_wake_helpers.py``.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from conductor_wake_helpers import _isolated_home  # noqa: F401
from conductor_wake_helpers import CONDUCTOR, WORKER, WORKER_B, _bind, _fire, _service

from kiro_crew import conductor_wake, work_ledger
from kiro_crew.autonudge_service import firing

PR_MESSAGE = "Babysit https://github.com/acme/widgets/pull/42 until it merges."


# ── stubs: a service whose one loop is a gated pull-request watch ───────────


def _pr_loop(*, active: bool = True, gate: bool = True, loop_id: str = "pr-1") -> SimpleNamespace:
    from kiro_crew.monitoring.models import MONITOR_STATE_VERSION

    monitor = SimpleNamespace(kind="gh-pr", target="acme/widgets#42", version=MONITOR_STATE_VERSION)
    return SimpleNamespace(
        id=loop_id, slot_key=CONDUCTOR, active=active, gate=gate, monitor=monitor
    )


class _PrSvc:
    """The tables ``_fire`` reads off a service, a loop table of one, and a recorder."""

    def __init__(self, loop: SimpleNamespace) -> None:
        self._loop = loop
        self._reconciler = None
        self._timers: dict[str, object] = {}
        self._pushed_ticks: set[str] = set()
        self._firing: set[str] = set()
        self._pulled_forward: set[str] = set()
        self._pull_forward_counts: dict[str, dict[str, list[float]]] = {}
        self._pull_forward_capped: set[tuple[str, str]] = set()
        self.marks: list[tuple[str, str]] = []
        self.fired: list[tuple[str, float]] = []

    def get_by_slot(self, slot_key: str) -> "SimpleNamespace | None":
        return self._loop if slot_key == CONDUCTOR else None

    def list_all(self) -> list:
        return [self._loop]

    def note_report_push(self, loop_id: str, board: str) -> None:
        self.marks.append((loop_id, board))

    async def fire_now(self, loop_id, *, defer_if_firing=False, delay=0.0):
        self.fired.append((loop_id, delay))
        self._pushed_ticks.add(loop_id)
        self._timers[loop_id] = asyncio.get_running_loop().create_future()
        return self._loop, "", 200


# ── the lookup ───────────────────────────────────────────────────────────────


def test_a_gated_pull_request_loop_is_the_one_a_report_pulls():
    svc = _PrSvc(_pr_loop())
    assert conductor_wake.work_ledger_loop_id(svc, CONDUCTOR) == ""
    assert conductor_wake.other_loop_id(svc, CONDUCTOR) == "pr-1"
    assert conductor_wake.report_loop_id(svc, CONDUCTOR) == "pr-1"


@pytest.mark.parametrize(
    "loop",
    [
        _pr_loop(active=False),
        # A structured ``monitor_watch``: a monitor and no gate. Its controller has no
        # prompt for the ledger's news to ride.
        _pr_loop(gate=False),
    ],
    ids=["stopped", "structured-watch"],
)
def test_no_loop_is_pulled_when_it_is_stopped_or_structured(loop):
    svc = _PrSvc(loop)
    assert conductor_wake.report_loop_id(svc, CONDUCTOR) == ""


def test_a_work_ledger_watch_is_never_the_other_loop():
    from kiro_crew.monitoring.models import MONITOR_STATE_VERSION

    ledger = SimpleNamespace(
        id="wl",
        slot_key=CONDUCTOR,
        active=True,
        gate=True,
        monitor=SimpleNamespace(
            kind="work-ledger", target=CONDUCTOR, version=MONITOR_STATE_VERSION
        ),
    )
    svc = _PrSvc(ledger)
    assert conductor_wake.other_loop_id(svc, CONDUCTOR) == ""
    assert conductor_wake.report_loop_id(svc, CONDUCTOR) == "wl"


# ── the push: same budget and batch as a ledger watch's ──────────────────────


def test_a_report_pulls_the_pr_loop_forward_and_marks_the_board(monkeypatch):
    monkeypatch.setenv(conductor_wake.WAKE_BATCH_ENV, "0")
    _bind(status="done")
    svc = _PrSvc(_pr_loop())

    loop_id = asyncio.run(_fire(svc, WORKER))

    assert loop_id == "pr-1"
    assert svc.fired == [("pr-1", 0.0)]
    assert svc.marks == [("pr-1", CONDUCTOR)]


def test_the_item_budget_still_caps_a_pr_loop_s_pulls(monkeypatch):
    monkeypatch.setenv(conductor_wake.WAKE_BATCH_ENV, "0")
    item_id = _bind(status="done")
    svc = _PrSvc(_pr_loop())
    now = time.time()
    svc._pull_forward_counts["pr-1"] = {item_id: [now] * conductor_wake.ITEM_PULLS_PER_HOUR}

    loop_id = asyncio.run(_fire(svc, WORKER))

    assert loop_id == ""
    assert svc.fired == [], "a capped item buys no pull-forward"
    assert svc.marks == [("pr-1", CONDUCTOR)], "its report is still read on the next tick"


def test_reports_inside_one_window_share_the_pr_loop_s_one_tick(monkeypatch):
    monkeypatch.setenv(conductor_wake.WAKE_BATCH_ENV, "30")
    _bind(WORKER, status="done")
    _bind(WORKER_B, status="done")
    svc = _PrSvc(_pr_loop())

    async def _drive() -> list[str]:
        return [await _fire(svc, WORKER), await _fire(svc, WORKER_B)]

    assert asyncio.run(_drive()) == ["pr-1", "pr-1"]
    assert svc.fired == [("pr-1", 30.0)], "the second report rode the armed tick"


def test_a_posture_change_leaves_a_pr_loop_on_its_own_schedule():
    svc = _PrSvc(_pr_loop())

    fired = asyncio.run(conductor_wake._fire_watched(svc, conductor_wake.POSTURE_ITEM))

    assert fired == []
    assert svc.fired == [] and svc.marks == []


# ── the tick on the REAL service ─────────────────────────────────────────────


def _pr_service_tick(
    tmp_path, monkeypatch, *, mark: bool = True, stalled: bool = False
) -> "tuple[SimpleNamespace, list[str], list[str], list[str]]":
    """Arm a real gated PR loop on the conductor, run one tick, and record what it did.

    Returns ``(loop, fired texts, gate calls, holds)``. The loop's own gate and the held
    loop's PR read are stubbed: both would call ``gh``.
    """
    import kiro_crew.autonudge as autonudge

    monkeypatch.setenv("KIROCREW_AUTONUDGE", "1")
    fired: list[str] = []
    gated: list[str] = []
    holds: list[str] = []
    result: dict = {}

    async def _drive() -> None:
        svc = _service(tmp_path / "an")
        monkeypatch.setattr(autonudge, "get_instance", lambda: svc)
        loop = await svc.add(CONDUCTOR, PR_MESSAGE, idle_secs=3600, gate=True)
        assert loop.monitor is not None and loop.monitor.kind == "gh-pr", "precondition"
        due = time.time() + 1800
        loop.next_due_ts = due

        async def _on_fire(fired_loop) -> bool:
            fired.append(svc.pending_report_briefs(fired_loop.id))
            return True

        async def _gate(gated_loop) -> bool:
            gated.append(gated_loop.id)
            return True

        async def _hold(_svc, held_loop) -> None:
            holds.append(held_loop.id)

        svc._on_fire = _on_fire
        svc._monitor_tick_is_quiet = _gate  # type: ignore[method-assign]
        svc._arm_timer = lambda *_a, **_k: None  # type: ignore[method-assign]
        monkeypatch.setattr(firing, "hold_tick", _hold)
        loop.approval_stalled = stalled
        if mark:
            svc.note_report_push(loop.id, CONDUCTOR)
        try:
            await svc._timer(loop, delay=0.0)
        finally:
            svc.stop()
        result.update(
            due=due,
            next_due=loop.next_due_ts,
            followup=loop.monitor.followup_ticks,
            owed=svc.pending_report_briefs(loop.id),
            marked=loop.id in svc._report_pushes,
        )

    asyncio.run(_drive())
    return SimpleNamespace(**result), fired, gated, holds


def test_a_pushed_tick_delivers_the_report_without_the_pr_gate(tmp_path, monkeypatch):
    item_id = _bind(status="done")

    state, fired, gated, _holds = _pr_service_tick(tmp_path, monkeypatch)

    assert gated == [], "the PR gate would answer quiet for a pull request that did not move"
    assert len(fired) == 1 and fired[0].startswith("[work-ledger wake]")
    assert item_id in fired[0]
    assert state.owed == "", "the briefs are released once the turn landed"
    assert state.next_due == state.due, "the PR loop's own deadline is kept"
    assert state.followup == 0, "a report turn buys the PR watch no gate-free tick"


def test_a_tick_with_no_mark_runs_the_pr_gate_alone(tmp_path, monkeypatch):
    _bind(status="done")

    _state, fired, gated, _holds = _pr_service_tick(tmp_path, monkeypatch, mark=False)

    assert len(gated) == 1
    assert fired == [], "the stubbed gate answered quiet"


def test_a_marked_tick_with_nothing_new_falls_back_to_the_pr_gate(tmp_path, monkeypatch):
    item_id = _bind(status="done")
    work_ledger.apply_conductor_action(CONDUCTOR, "close", item_id=item_id, state="abandoned")

    state, fired, gated, _holds = _pr_service_tick(tmp_path, monkeypatch)

    assert len(gated) == 1, "no report news, so the loop's own subject is checked"
    assert fired == []
    assert not state.marked


def test_an_approval_stalled_pr_loop_delivers_no_report(tmp_path, monkeypatch):
    _bind(status="done")

    state, fired, gated, holds = _pr_service_tick(tmp_path, monkeypatch, stalled=True)

    assert fired == [] and gated == []
    assert len(holds) == 1
    assert state.marked, "the report is still owed to the tick after the hold"


# ── the delivered text ───────────────────────────────────────────────────────


def test_the_fire_text_of_a_pr_loop_is_its_report_briefs_alone():
    """A PR loop's own owed wake is never rendered as ledger news."""
    from kiro_crew.slack.gateway_runtime import nudge_dashboard_fire as fire

    loop = _pr_loop()
    service = SimpleNamespace(
        pending_wake_briefs=lambda _id: "pr probe text",
        pending_report_briefs=lambda _id: "[work-ledger wake] it_1 done",
    )
    orch = SimpleNamespace(autonudge_svc=service)

    text = asyncio.run(fire._work_ledger_wake_text(orch, loop))

    assert "[work-ledger wake] it_1 done" in text
    assert "pr probe text" not in text
    assert fire._work_ledger_wake_loop(orch, loop, None) is True
    service.pending_report_briefs = lambda _id: ""
    assert fire._work_ledger_wake_loop(orch, loop, None) is False
