"""Async proxy resolution keeps environment reads on the event loop."""

from __future__ import annotations

import asyncio
import threading
import urllib.request
from typing import Any

import pytest

from kiro_crew import http_proxy

_TARGET = "https://service.example/v1"
_PROXY_VARS = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy")


@pytest.fixture
def os_matcher_threads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """NO_PROXY alone plus an OS proxy, as on Windows or macOS."""
    for name in _PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(urllib.request, "getproxies_environment", lambda: {"no": "example.test"})
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda host: False)
    monkeypatch.setattr(http_proxy, "_system_proxies", lambda: {"https": "http://p:3128"})
    monkeypatch.setattr(http_proxy, "_os_reader", lambda: dict)
    threads: list[int] = []

    def matcher(host: str) -> bool:
        threads.append(threading.get_ident())
        return False

    monkeypatch.setattr(http_proxy, "_os_bypass", lambda: matcher)
    return threads


def _run(coro_fn: Any) -> tuple[Any, int]:
    async def main() -> tuple[Any, int]:
        return await coro_fn(), threading.get_ident()

    return asyncio.run(main())


def test_shared_helper_runs_the_os_matcher_off_the_loop(
    os_matcher_threads: list[int],
) -> None:
    proxy, loop_thread = _run(lambda: http_proxy.resolve_proxy_off_loop(_TARGET))
    assert proxy == "http://p:3128"
    assert os_matcher_threads and loop_thread not in os_matcher_threads


def test_worker_never_reads_the_environment_the_loop_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    monkeypatch.setenv("NO_PROXY", "example.test")
    monkeypatch.setattr(http_proxy, "_system_proxies", lambda: {})
    monkeypatch.setattr(http_proxy, "_os_bypass", lambda: None)
    real_read = urllib.request.getproxies_environment
    readers: list[int] = []

    def recording_read() -> dict[str, str]:
        readers.append(threading.get_ident())
        return real_read()

    monkeypatch.setattr(urllib.request, "getproxies_environment", recording_read)

    async def resolve_while_writing() -> tuple[list[str | None], int]:
        stop = False

        async def writer() -> None:
            n = 0
            while not stop:
                os.environ[f"KC_CHURN_{n % 5}"] = "1"  # flake-ok: loop write under test
                os.environ.pop(f"KC_CHURN_{(n + 2) % 5}", None)
                n += 1
                await asyncio.sleep(0)

        task = asyncio.create_task(writer())
        try:
            answers = [await http_proxy.resolve_proxy_off_loop(_TARGET) for _ in range(100)]
        finally:
            stop = True
            await task
            for key in range(5):
                os.environ.pop(f"KC_CHURN_{key}", None)
        return answers, threading.get_ident()

    answers, loop_thread = asyncio.run(resolve_while_writing())
    assert answers == [None] * 100
    assert len(readers) >= 100
    assert set(readers) == {loop_thread}


def test_desktop_download_resolves_only_the_os_phase_off_loop(
    os_matcher_threads: list[int], monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import aiohttp

    from kiro_crew.platform import desktop_installer_update as desktop

    asked: list[tuple[str | None, int]] = []

    class Session:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "Session":
            return self

        async def __aexit__(self, *exc: Any) -> None:
            return None

        def get(self, url: str, proxy: str | None = None) -> Any:
            asked.append((proxy, threading.get_ident()))
            raise OSError("stop after proxy handoff")

    monkeypatch.setattr(aiohttp, "ClientSession", Session)
    release = desktop.FeedRelease("1.0.0", "https://downloads.example/setup.exe", "", 1, "stable")

    async def download() -> None:
        with pytest.raises(desktop.DesktopUpdateError):
            await desktop._download(release, tmp_path / "out.part")

    _, loop_thread = _run(download)
    assert asked == [("http://p:3128", loop_thread)]
    assert os_matcher_threads and loop_thread not in os_matcher_threads


def test_async_slack_callers_use_the_off_loop_resolver() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "kiro_crew" / "slack"
    paths = (
        "client.py",
        "code_channels/approval_picker.py",
        "events_slash.py",
        "interactions.py",
        "interactions_approvals.py",
        "interactions_context.py",
        "interactions_sessions.py",
        "interactions_settings.py",
    )
    stale = []
    for relative in paths:
        text = (root / relative).read_text(encoding="utf-8")
        if "resolve_proxy(" in text:
            stale.append(relative)
    assert stale == []


def test_no_thread_hop_on_a_platform_without_an_os_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "getproxies_environment", lambda: {})
    monkeypatch.setattr(http_proxy, "_os_reader", lambda: None)
    hops: list[Any] = []

    async def to_thread(fn: Any, *args: Any) -> Any:
        hops.append(fn)
        return fn(*args)

    monkeypatch.setattr(http_proxy.asyncio, "to_thread", to_thread)
    proxy, _ = _run(lambda: http_proxy.resolve_proxy_off_loop(_TARGET))
    assert proxy is None
    assert hops == []
