"""End one idle session's runtime for memory, through the idle timeout's own end path.

``rfc-small-machine-footprint.md`` section 3.4 part 2: at the ``critical`` posture the
dashboard (``dashboard/idle_chat_pressure.py``) picks the idle chat that has been idle
longest and calls :func:`end_idle_for_memory` for each session on its runtime. The end
is the idle sweep's (``SessionCleanup._expire_idle``): the transcript is consolidated
and kept, ``reset`` stops the process, and the next message resumes the chat on a new
runtime. Unlike the idle sweep it tells the chat nothing (``on_idle_expired`` is not
called), and it is stricter about work the session may still own:

* an in-flight completion injection, attached sub-agent work or a turn keeps it, read
  again after the only await, as the idle sweep reads them;
* ANY background launch the harness recorded keeps it, inside the hold or past it: the
  record is never cleared while the process lives, and the tool-tree scan the caller
  runs does not see a harness's own background work on every backend.

The caller has already judged everything a slot or the process tree can say (a Bot's
own chat, children, a live process, the one-minute start grace); this module judges
only what the session registry can say, so the two never disagree on a key.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kiro_crew.session_cleanup import SessionCleanup, SessionEntry

logger = logging.getLogger(__name__)

#: The ``source`` the security event log records for the consolidation this end starts.
SEL_SOURCE = "memory_pressure"


def session_is_quiet(cleanup: "SessionCleanup", key: str, session: "SessionEntry") -> bool:
    """Whether *session* under *key* shows no work the registry can see. Synchronous.

    No turn (the turn permit, the provider's own turn), no completion injection, no
    recorded harness background launch, not an unclaimed pre-warm (the pre-warm trim,
    ``dashboard/prewarm_pressure.py``, owns those), not a persistent or channel
    session and not on the idle timeout's exempt list. Each read that cannot answer
    keeps the session.
    """
    deps = cleanup._deps
    owner = cleanup._owner
    if owner._sessions.get(key) is not session:
        return False
    if key in deps.get_persistent_keys() or key.startswith(deps.get_channel_prefix()):
        return False
    if key in cleanup._idle_exempt_keys():
        return False
    if session.semaphore.locked() or cleanup._injection_pending(key):
        return False
    first_turn = getattr(session, "first_turn", None)
    if getattr(first_turn, "is_new", False) is not False:
        return False
    if getattr(session, "lifecycle_turn_active", False) is not False:
        return False
    try:
        if deps.provider_has_active_turn(session.provider):
            return False
    except Exception:
        logger.debug("Active-turn probe failed for %s; keeping it", key, exc_info=True)
        return False
    return cleanup._harness_background_launch(session) is None


async def end_idle_for_memory(
    cleanup: "SessionCleanup", key: str, session: "SessionEntry", *, idle_secs: float
) -> bool:
    """End *session*'s runtime if it is still quiet; whether it ended. Never raises.

    The order is the idle sweep's: the sub-agent probe (the one await), then every
    synchronous read again, then the consolidation callback, then ``reset`` pinned
    to *session* with ``skip_if_busy`` and ``skip_if_injecting``, which re-check the
    turn and the injection under the registry lock.
    """
    owner: Any = cleanup._owner
    try:
        if not session_is_quiet(cleanup, key, session):
            return False
        if await cleanup._has_attached_subagents(key):
            logger.info("Memory critical: %s still has sub-agent work - left running", key)
            return False
        # The loop ran during that await: judge the session again before any side
        # effect, so a turn or an injection that began meanwhile keeps it.
        if not session_is_quiet(cleanup, key, session):
            logger.info("Memory critical: %s became active - left running", key)
            return False
        logger.warning(
            "Memory critical: ending the runtime of idle session %s (idle %.0fs)",
            key,
            idle_secs,
        )
        if owner.on_session_expire:
            try:
                cleanup._deps.sel_factory().log_api_access(
                    caller="session_manager",
                    operation="consolidate_session_expire",
                    outcome="allowed",
                    source=SEL_SOURCE,
                    resources=key,
                )
                owner.on_session_expire(key)
            except Exception:
                logger.debug("on_session_expire (or SEL) failed for %s", key, exc_info=True)
        # Expiry recycles a PROCESS: the conversation stays on disk and resumes
        # through ``session/load``, so the session's sub-agent runs are left alone,
        # as on the idle sweep (no ``ends_conversation``).
        ended = bool(
            await owner.reset(
                key,
                expect_session=session,
                skip_if_busy=True,
                skip_if_injecting=True,
            )
        )
        if not ended:
            logger.info("Memory critical: %s not reset (busy, or the key changed hands)", key)
        return ended
    except Exception:
        logger.warning("Memory critical: ending idle session %s failed", key, exc_info=True)
        return False
