"""Idle chats under critical memory: end one idle chat's runtime per pressure sample.

``rfc-small-machine-footprint.md`` section 3.4 part 2. While the host's memory
posture is ``critical``, the resource-pressure notifier samples every 5 s, and each
sample hands its reading here. Each ``critical`` sample ends the runtime of at most
ONE idle chat, the one idle longest, so memory is read again between two ends and
the ends stop as soon as the posture leaves ``critical``. The end is the idle
timeout's own (``session_idle_pressure.end_idle_for_memory``): the transcript stays
and the next message resumes the chat on a new runtime. Nothing is shown to the
person.

A chat is idle here only when all of these hold, and each read that cannot answer
keeps every chat:

* no turn running, no completion injection, no harness background launch, not an
  unclaimed pre-warm (``session_idle_pressure.session_is_quiet``);
* no sub-agent work attached, read through the idle sweep's own probe;
* no workers: no chat it created (``session_tree_projection.created_children``) is
  still open;
* no live process it started: no tool tree under its runtime
  (``session_memory_guard.scan``, the guard's own walk, which steps over MCP
  servers), and no active auto-nudge loop or monitor bound to it;
* not a Bot's own chat, nor a chat a Bot's thread created;
* its runtime did not start in the last :data:`START_GRACE_SECS`;
* not app-owned and not in the foreground of a connected dashboard: nothing a
  person is using is released.

With the ``chat_runtime_sharing`` preview on, one runtime serves several sessions;
it is ended only when every session on it qualifies, and then each of them is
ended. Runtimes are ranked by their most recent activity, so a runtime one live
chat still uses is the last one picked.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from kiro_crew import resource_status

if TYPE_CHECKING:
    from kiro_crew.dashboard.state import DashboardState
    from kiro_crew.resource_status import ResourceStatus

logger = logging.getLogger(__name__)

#: A runtime younger than this is never ended: it was started for someone who is
#: about to use it, and ending it would cost the cold start it just paid for.
START_GRACE_SECS = 60.0


@dataclass(frozen=True)
class _Runtime:
    """One live runtime and the sessions on it, as one sample read them."""

    pid: int
    sessions: tuple[tuple[str, Any], ...]
    last_used: float


def wire_idle_chat_pressure(state: "DashboardState") -> None:
    """Hand each resource-pressure sample of *state*'s notifier to the idle-chat end."""
    notifier = getattr(state, "resource_pressure_notifier", None)
    if notifier is None or getattr(state, "sessions", None) is None:
        return
    running: set[asyncio.Task[Any]] = set()

    def _on_sample(status: "ResourceStatus") -> "asyncio.Task[list[str]] | None":
        """Start one end at ``critical`` unless one is running; return its task."""
        from kiro_crew.dashboard.chat_runner import shutdown_event

        if status.decision_posture != resource_status.POSTURE_CRITICAL:
            return None
        if running or shutdown_event.is_set():
            return None
        task = asyncio.get_running_loop().create_task(_end_one_logged(state))
        running.add(task)
        task.add_done_callback(running.discard)
        return task

    notifier.idle_chat_pressure = _on_sample


async def _end_one_logged(state: "DashboardState") -> list[str]:
    try:
        return await end_one_idle_chat(state)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning("Ending an idle chat under critical memory failed", exc_info=True)
        return []


async def end_one_idle_chat(state: "DashboardState") -> list[str]:
    """End the runtime of the chat idle longest that qualifies; the keys it ended."""
    from kiro_crew import session_memory_guard as guard
    from kiro_crew.executors import maintenance_executor

    sessions = state.sessions
    cleanup = sessions._cleanup_boundary()
    chats = _open_chats(state)
    if chats is None:
        return []
    inputs = await guard.guard_inputs(sessions)
    loop = asyncio.get_running_loop()
    trees = await loop.run_in_executor(
        maintenance_executor(),
        _runtimes_with_tools,
        inputs.runtimes,
        inputs.protected,
        inputs.spawned,
    )
    if trees is None:
        return []  # this host cannot see which processes a chat started
    walked, with_tools = trees
    runtimes = _qualifying_runtimes(
        state, cleanup, chats, inputs.tenants, walked, with_tools, time.time()
    )
    for runtime in runtimes:
        ended = await _end_runtime(cleanup, runtime)
        if ended:
            return ended
    return []


def _open_chats(state: "DashboardState") -> "dict[str, list[Any]] | None":
    """Each open chat's session key and the slots on it, or ``None`` when a read fails.

    Several tabs can run one session (aliases on one transcript); the session is a
    candidate only when every one of them qualifies.
    """
    from kiro_crew.dashboard.chat_utils import effective_session_key

    chats: dict[str, list[Any]] = {}
    try:
        for slot in list(state._slots.values()):
            chats.setdefault(effective_session_key(slot), []).append(slot)
    except Exception:
        logger.debug("Idle chat end: the open chats could not be read", exc_info=True)
        return None
    return chats


def _runtimes_with_tools(
    runtimes: dict[int, str], protected: frozenset[int], spawned: dict[int, str | None]
) -> tuple[frozenset[int], frozenset[int]] | None:
    """``(runtimes walked, runtimes with a live tool tree)``, or ``None`` with no view.

    BLOCKING: reads the host's process table, so it runs on the maintenance
    executor. A runtime whose pid carries a start identity other than the one its
    client recorded is not walked, so it is not in the first set and is never ended.
    """
    from kiro_crew import session_memory_guard as guard

    view = guard.host_view()
    if view is None:
        return None
    ours = {
        pid: key
        for pid, key in runtimes.items()
        if spawned.get(pid) and view.start_id(pid) == spawned[pid]
    }
    found = guard.scan(ours, protected, view)
    return frozenset(ours), frozenset(c.runtime_pid for c in found)


def _qualifying_runtimes(
    state: "DashboardState",
    cleanup: Any,
    chats: dict[str, list[Any]],
    tenants: dict[int, list[str]],
    walked: frozenset[int],
    with_tools: frozenset[int],
    now: float,
) -> list[_Runtime]:
    """The runtimes every session of which is an idle chat, longest idle first."""
    from kiro_crew.dashboard import slot_retention
    from kiro_crew.session_idle_pressure import session_is_quiet

    looped = slot_retention.live_loop_slot_keys()
    workers = _chats_with_open_workers(state)
    if looped is None or workers is None:
        return []
    foreground = slot_retention.foreground_slot_keys(state)
    registry = cleanup._owner._sessions
    out: list[_Runtime] = []
    for pid, keys in tenants.items():
        if pid not in walked or pid in with_tools:
            continue
        held: list[tuple[str, Any]] = []
        for key in keys:
            session = registry.get(key)
            slots = chats.get(key)
            if (
                session is None
                or not slots
                or not all(_chat_qualifies(s, looped, workers, foreground) for s in slots)
                or now - _created_at(session) < START_GRACE_SECS
                or not session_is_quiet(cleanup, key, session)
            ):
                break
            held.append((key, session))
        else:
            if held:
                last = max(float(getattr(s, "last_used", 0.0)) for _k, s in held)
                out.append(_Runtime(pid, tuple(held), last))
    out.sort(key=lambda r: r.last_used)
    return out


def _created_at(session: Any) -> float:
    created = getattr(session, "created_at", None)
    if isinstance(created, (int, float)) and not isinstance(created, bool):
        return float(created)
    return float("inf")  # unknown age: inside the grace, so kept


def _chat_qualifies(slot: Any, looped: set[str], workers: set[str], foreground: set[str]) -> bool:
    """What the slot alone says: not running, not a Bot's, no loop, no workers, not in view."""
    name = getattr(slot, "key", "")
    return not (
        getattr(slot, "running", True)
        or getattr(slot, "_app", None)
        or name in looped
        or name in workers
        or name in foreground
        or _is_bots_own(slot)
    )


def _is_bots_own(slot: Any) -> bool:
    """Whether *slot* is a Bot's thread, runs a Bot's own agent, or a Bot's thread made it."""
    from kiro_crew import crew_mode, mate_worker
    from kiro_crew.bot_pause import is_bot_thread_key
    from kiro_crew.crew_log.session_tree_projection import creator_of
    from kiro_crew.dashboard.agent_no_tools_notice import _is_bot_slot

    name = getattr(slot, "key", "")
    try:
        return bool(
            _is_bot_slot(slot)
            or crew_mode.slot_is_mate_thread(slot)
            or is_bot_thread_key(name)
            or mate_worker.is_mate_owned_agent(str(getattr(slot, "agent", "") or ""))
            or is_bot_thread_key(creator_of(name))
        )
    except Exception:
        logger.debug("Idle chat end: Bot check failed for %s; keeping it", name, exc_info=True)
        return True


def _chats_with_open_workers(state: "DashboardState") -> "set[str] | None":
    """The open chats that created another chat still open; ``None`` when unknown.

    Unknown while the session tree is not seeded for this store or stands for a
    failed seed: an unseeded tree names no children, which is not the same as none.
    """
    from kiro_crew.crew_log import session_tree_projection as tree

    try:
        proj = tree.projection()
        if not proj.seeded_for_current_store or proj.seed_given_up:
            return None
        open_names = set(state._slots)
        return {
            name for name in open_names if any(c in open_names for c in tree.created_children(name))
        }
    except Exception:
        logger.debug("Idle chat end: the session tree could not be read", exc_info=True)
        return None


async def _end_runtime(cleanup: Any, runtime: _Runtime) -> list[str]:
    """End every session on *runtime*; the keys that ended."""
    from kiro_crew.session_idle_pressure import end_idle_for_memory

    ended: list[str] = []
    now = cleanup._deps.monotonic()
    for key, session in runtime.sessions:
        idle = now - float(getattr(session, "last_used", now))
        if await end_idle_for_memory(cleanup, key, session, idle_secs=idle):
            ended.append(key)
    if ended:
        logger.info(
            "Memory critical: ended %d idle chat session(s) on runtime %d: %s",
            len(ended),
            runtime.pid,
            ", ".join(ended),
        )
    return ended
