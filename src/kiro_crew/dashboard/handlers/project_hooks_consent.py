"""Dashboard handler for the owner's per-folder project-hooks choice.

``PUT /api/project-hooks/consent`` ``{"folder": str, "enabled": bool}`` records
whether a KAS session in *folder* runs a folder agent's own ``hooks``
(``kiro_crew.project_hooks_consent``). ``GET /api/project-hooks/consent?folder=``
reads one folder's current state back, read-only. Both are OWNER-gated, the same
gate the other consent records use: a Slack-allow-listed non-owner authenticates
with ``app == ""`` too, and the owner predicate refuses them. Every change is
SEL-audited, and so is a refused read.

Known limit, as for the other owner switches: the owner gate is an identity check,
not proof that a human clicked.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TypeGuard

from aiohttp import web

from kiro_crew import project_hooks_consent
from kiro_crew.dashboard.handlers._shared import _owner_denial_response
from kiro_crew.dashboard.handlers.source_providers import is_owner_dashboard_request

logger = logging.getLogger(__name__)

_CODE_OWNER_REQUIRED = "dashboard_owner_required"
_CODE_INVALID_JSON = "invalid_json"
_CODE_INVALID_BODY = "project_hooks_consent_invalid_body"
_CODE_WRITE_FAILED = "project_hooks_consent_write_failed"
_CODE_STORE_FULL = "project_hooks_consent_store_full"
_CODE_CONFIG_CHANGED = "project_hooks_config_changed"
_CODE_CONFIG_BLOCKED = "project_hooks_config_blocked"

#: The longest folder path accepted, so a request cannot grow the record unbounded.
_MAX_FOLDER_CHARS = 4096

#: The tiers this gateway's cards write. Absent means all tiers (an old non-dashboard client);
#: a PRESENT value outside this set is refused (400). The sibling PR that shares this
#: handler adds ``claude`` to its own copy, so the merged set is the union.
_KNOWN_TIERS = frozenset({"kas", "harness"})


def _audit(*, caller: str, outcome: str, detail: str = "") -> None:
    """Record a change or a refusal in the SEL. Never raises."""
    try:
        from kiro_crew.sel import sel

        sel().log_api_access(
            caller=caller,
            operation=f"project_hooks_consent.{outcome}",
            outcome=outcome,
            source="project-hooks-consent",
            resources=detail[:200],
        )
    except Exception:  # noqa: BLE001 - an audit failure must not break the request
        logger.debug("could not write the project-hooks consent audit event", exc_info=True)


def _folder_param_ok(folder: object) -> TypeGuard[str]:
    """The PUT's own folder check: a non-empty absolute path within the length bound."""
    return (
        isinstance(folder, str)
        and bool(folder)
        and len(folder) <= _MAX_FOLDER_CHARS
        and os.path.isabs(folder)
    )


def _folder_state(folder: str, tier: str = "kas", backend: str | None = None) -> dict | None:
    """``{"state", "enabled"}`` for one folder, or ``None`` when it is not a directory.

    ``state`` is the owner's Crew choice (``on``, ``off``, or ``unset``; a record
    that cannot be read is ``off``) and ``enabled`` whether the hooks run now
    (kiro-cli's trust included). Only these two values: no other folder, path or
    record content. Read-only, and any failure reads as off.
    """
    if project_hooks_consent.folder_key(folder) is None:
        return None
    try:
        choice = project_hooks_consent.crew_choice(folder)
        if tier == "harness":
            # The opencode / MiMo project-config card reads its OWN tier, not a KAS
            # agent's hooks: ``enabled`` is whether the folder's harness config now
            # loads, so the card shows the real state after a reload or a Turn on, and a
            # changed or un-vouchable config reads back as off rather than borrowing the
            # KAS hook fingerprint's answer. ``backend`` names the ONE backend the card
            # speaks for, so a folder that holds both opencode and MiMo reports each
            # card's own state; only an old row that carried no backend falls back to the
            # whole tier (held if ANY gated backend is held).
            from kiro_crew.agent_sdk.project_config_gate import (
                DISABLE_ENV_VAR,
                is_gated_backend,
                project_config_held,
            )

            if backend is not None and is_gated_backend(backend):
                enabled = not project_config_held(folder, backend)
            else:
                enabled = not any(project_config_held(folder, b) for b in DISABLE_ENV_VAR)
        else:
            enabled, _source = project_hooks_consent.hooks_enabled(folder)
    except Exception:  # noqa: BLE001 - fail closed: an unread state is off
        logger.debug("could not read the project-hooks choice", exc_info=True)
        return {"state": "off", "enabled": False}
    if choice is None:
        state = "unset"
    elif choice == project_hooks_consent.ON:
        state = "on"
    else:  # OFF, or UNREADABLE
        state = "off"
    return {"state": state, "enabled": bool(enabled)}


async def api_project_hooks_consent_get(request: web.Request) -> web.Response:
    """GET /api/project-hooks/consent?folder= -- one folder's current choice, read-only.

    Same owner gate and folder check as the PUT, so the notice card can show the
    real state after a reload instead of the state its old transcript row recorded.
    """
    if not is_owner_dashboard_request(request):
        caller = str(request.get("user") or "anonymous")
        await asyncio.to_thread(_audit, caller=caller, outcome="denied", detail="non-owner read")
        return _owner_denial_response(request, "dashboard owner required", _CODE_OWNER_REQUIRED)
    folder = request.query.get("folder")
    # ``tier`` selects which part of the folder's one choice the card reads back:
    # ``kas`` (default) a folder agent's own hooks, ``harness`` the folder's opencode /
    # MiMo project config. An unknown tier reads as the KAS default.
    tier = "harness" if request.query.get("tier") == "harness" else "kas"
    # ``backend`` names which gated harness the harness-tier card speaks for; an unknown
    # or absent value leaves ``_folder_state`` to read the whole tier (old rows).
    backend = request.query.get("backend")
    if not _folder_param_ok(folder):
        return web.json_response(
            {"error": "folder must be an absolute path", "code": _CODE_INVALID_BODY}, status=400
        )
    found = await asyncio.to_thread(_folder_state, folder, tier, backend)
    if found is None:
        return web.json_response(
            {"error": "folder is not an existing directory", "code": _CODE_INVALID_BODY}, status=400
        )
    # Per-folder and owner-only: never stored by a cache another viewer could read.
    return web.json_response(found, headers={"Cache-Control": "no-store"})


async def api_project_hooks_consent_put(request: web.Request) -> web.Response:
    """PUT /api/project-hooks/consent -- record ``on`` or ``off`` for one folder."""
    caller = str(request.get("user") or "anonymous")
    if not is_owner_dashboard_request(request):
        await asyncio.to_thread(_audit, caller=caller, outcome="denied", detail="non-owner caller")
        return _owner_denial_response(request, "dashboard owner required", _CODE_OWNER_REQUIRED)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid JSON", "code": _CODE_INVALID_JSON}, status=400)
    folder = body.get("folder") if isinstance(body, dict) else None
    enabled = body.get("enabled") if isinstance(body, dict) else None
    # ``tier`` scopes the choice to the card the owner clicked: ``kas`` the folder's own
    # agent hooks, ``harness`` its opencode / MiMo project config. Every dashboard card
    # (the KAS card included) sends its own tier. ABSENT defaults to ``kas`` -- exactly
    # what an absent tier meant before the harness tier existed -- so a legacy or
    # stale-tab client that sends no tier approves ONLY the folder's KAS hooks, never its
    # opencode / MiMo project config (which it was never shown). A tier that is PRESENT
    # but not one this gateway knows is a client/gateway mismatch -- refuse it with a 400.
    tier_raw = body.get("tier") if isinstance(body, dict) else None
    # A non-string tier (``[]``, a number) is as malformed as an unknown string -- 400,
    # never a 500 from a membership test on an unhashable value.
    if tier_raw is not None and (not isinstance(tier_raw, str) or tier_raw not in _KNOWN_TIERS):
        return web.json_response(
            {"error": f"tier must be one of {sorted(_KNOWN_TIERS)}", "code": _CODE_INVALID_BODY},
            status=400,
        )
    tier = (
        tier_raw if tier_raw is not None else "kas"
    )  # absent = KAS only, as before the harness tier
    # ``backend`` scopes a harness-tier choice to the one backend the card showed, so its
    # Turn on does not approve a sibling backend's unseen config; validated against the
    # gated set, and ignored unless the tier is ``harness``. The ``isinstance`` guard keeps
    # a non-string backend (``{}``) out of the dict-membership test, so it is ignored, not
    # a 500.
    from kiro_crew.agent_sdk.project_config_gate import is_gated_backend

    backend_raw = body.get("backend") if isinstance(body, dict) else None
    backend = (
        backend_raw
        if (tier == "harness" and isinstance(backend_raw, str) and is_gated_backend(backend_raw))
        else None
    )
    # A harness-tier write speaks for exactly ONE gated backend and records only that
    # backend's digest. Refuse a harness write that names no valid backend (400) rather
    # than letting it fall through to a write that would approve every gated backend's
    # config at once -- a card only ever showed one backend's files.
    if tier == "harness" and backend is None:
        return web.json_response(
            {
                "error": "a harness-tier choice must name a gated backend",
                "code": _CODE_INVALID_BODY,
            },
            status=400,
        )
    # The digest the card showed rides in ``prints`` -- the shared "digests its row
    # showed" field (a Claude turn-on names its settings-file digests the same way). For
    # the harness tier it is a single ``{backend: digest}`` entry, mirroring the stored
    # shape; the write refuses (409) if the config digests differently now. 64-char hex,
    # else ignored.
    prints = body.get("prints") if isinstance(body, dict) else None
    expect_digest = None
    if backend is not None and isinstance(prints, dict):
        shown = prints.get(backend)
        if isinstance(shown, str) and len(shown) == 64:
            expect_digest = shown
    if not isinstance(enabled, bool) or not _folder_param_ok(folder):
        return web.json_response(
            {
                "error": "folder must be an absolute path and enabled a boolean",
                "code": _CODE_INVALID_BODY,
            },
            status=400,
        )
    try:
        key = await asyncio.to_thread(
            project_hooks_consent.set_choice,
            folder,
            enabled,
            tier=tier,
            backend=backend,
            expect_digest=expect_digest,
        )
    except ValueError:
        return web.json_response(
            {"error": "folder is not an existing directory", "code": _CODE_INVALID_BODY}, status=400
        )
    except project_hooks_consent.HarnessConfigChanged as exc:
        await asyncio.to_thread(_audit, caller=caller, outcome="denied", detail="config changed")
        return web.json_response({"error": str(exc), "code": _CODE_CONFIG_CHANGED}, status=409)
    except project_hooks_consent.HarnessConfigBlocked as exc:
        await asyncio.to_thread(_audit, caller=caller, outcome="denied", detail="config blocked")
        return web.json_response({"error": str(exc), "code": _CODE_CONFIG_BLOCKED}, status=409)
    except project_hooks_consent.StoreFull as exc:
        return web.json_response({"error": str(exc), "code": _CODE_STORE_FULL}, status=409)
    except OSError as exc:
        logger.error("could not record the project-hooks choice: %s", type(exc).__name__)
        return web.json_response(
            {"error": "could not record the choice", "code": _CODE_WRITE_FAILED}, status=500
        )
    await asyncio.to_thread(
        _audit, caller=caller, outcome="enabled" if enabled else "disabled", detail=key
    )
    return web.json_response({"ok": True, "enabled": enabled})
