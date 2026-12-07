"""Explicit HTTP proxy selection without HTTP-client credential discovery."""

from __future__ import annotations

import asyncio
import os
import urllib.parse
import urllib.request
from collections.abc import Callable

import aiohttp

#: The environment keys the HTTP clients read, before stdlib normalization.
_PROXY_ENV_VARS = (
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "ALL_PROXY",
    "https_proxy",
    "http_proxy",
    "all_proxy",
)
#: The normalized keys returned by ``getproxies_environment``.
HTTP_PROXY_KEYS = ("https", "http", "all")
_USABLE_PROXY_SCHEMES = frozenset({"http", "https"})


class ProxyUnavailable(aiohttp.ClientError):
    """A configured proxy cannot be used by the HTTP clients.

    The message names the configured route so an operator can fix it, but keeps
    only its scheme, host and port. The raw value and its userinfo are never
    retained on the exception.
    """

    def __init__(self, proxy: str) -> None:
        redacted = "<unparseable proxy>"
        scheme_sep = proxy.find("://")
        authority_start = scheme_sep + 3 if scheme_sep >= 0 else 0
        last_at = proxy.rfind("@")
        ambiguous_userinfo = last_at >= authority_start and any(
            marker in proxy[authority_start:last_at] for marker in ("#", "?", "/")
        )
        if not ambiguous_userinfo:
            try:
                parsed = urllib.parse.urlsplit(proxy)
                host = parsed.hostname or ""
                port = parsed.port  # validate the lazy port parser
                if parsed.geturl() == proxy and host:
                    netloc = f"[{host}]" if ":" in host else host
                    if port is not None:
                        netloc = f"{netloc}:{port}"
                    redacted = f"{parsed.scheme}://{netloc}" if parsed.scheme else netloc
            except ValueError:
                pass
        super().__init__(
            f"Proxy configured but the HTTP clients cannot use it: {redacted}; "
            "set an HTTP or HTTPS proxy"
        )


def env_or_system_proxy() -> str | None:
    """Return a channel startup proxy with main's first-set precedence.

    Channel clients know each request destination, so they apply its bypass and
    validate the chosen scheme in :func:`proxy_for_url`. Startup only preserves
    main's upper-then-lower environment order, then its HTTPS/HTTP OS fallback.
    """
    configured = _channel_environment_proxy()
    if configured is not None:
        return configured
    return _channel_system_proxy()


def _channel_environment_proxy() -> str | None:
    """First non-empty channel proxy variable, in main's documented order."""
    for name in _PROXY_ENV_VARS:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _channel_system_proxy() -> str | None:
    """Main's HTTPS-then-HTTP channel pick from OS settings only."""
    proxies = _system_proxies()
    return proxies.get("https") or proxies.get("http") or None


def _pick(env: dict[str, str]) -> str | None:
    """Select from an environment snapshot, reading the OS only when needed."""
    if _env_names_proxy(env):
        return usable_proxy(env, HTTP_PROXY_KEYS, schemeless=True)
    return usable_proxy(_system_proxies(), configured_keys=("socks",))


async def env_or_system_proxy_off_loop() -> str | None:
    """Return the channel startup proxy with only the OS read in a worker."""
    configured = _channel_environment_proxy()
    if configured is not None:
        return configured
    return await asyncio.to_thread(_channel_system_proxy) if _os_reader() is not None else None


def _env_names_proxy(env: dict[str, str], keys: tuple[str, ...] = HTTP_PROXY_KEYS) -> bool:
    """Whether *env* names a proxy under one of the HTTP clients' keys."""
    return any(env.get(key) for key in keys)


def _system_proxies() -> dict[str, str]:
    """Return OS proxy settings alone, or ``{}`` on a platform with none."""
    reader = _os_reader()
    return dict(reader()) if reader else {}


def resolve_proxy(url: str) -> str | None:
    """Resolve a usable proxy for *url*, respecting its environment and OS bypass."""
    env = proxy_environment()
    if is_bypassed(url, env=env):
        return None
    return _pick(env)


def usable_proxy(
    proxies: dict[str, str],
    keys: tuple[str, ...] = ("https", "http"),
    *,
    schemeless: bool = False,
    configured_keys: tuple[str, ...] = (),
) -> str | None:
    """Return the first usable entry, direct only when no proxy is configured.

    All entries under *keys* are considered before refusal, so an unsupported
    HTTPS entry does not shadow a usable HTTP entry. *configured_keys* names OS
    settings (notably ``socks``) that also prove the operator configured a
    route. A schemeless environment value remains accepted as before.
    """
    usable = usable_entry(proxies, keys, schemeless=schemeless)
    if usable is not None:
        return usable
    configured = next(
        (proxies.get(key) for key in (*keys, *configured_keys) if proxies.get(key)),
        None,
    )
    if configured is not None:
        raise ProxyUnavailable(configured)
    return None


def usable_entry(
    proxies: dict[str, str],
    keys: tuple[str, ...] = ("https", "http"),
    *,
    schemeless: bool = False,
) -> str | None:
    """Return the first HTTP(S) entry under *keys*, without side effects."""
    for proxy in (proxies.get(key) for key in keys):
        if proxy and (
            _scheme(proxy) in _USABLE_PROXY_SCHEMES or (schemeless and "://" not in proxy)
        ):
            return proxy
    return None


def proxy_environment() -> dict[str, str]:
    """Return the ``*_proxy`` environment snapshot the loop owns."""
    return urllib.request.getproxies_environment()


def os_phase_needed(env: dict[str, str], keys: tuple[str, ...] = HTTP_PROXY_KEYS) -> bool:
    """Whether this platform must read OS settings for the snapshot *env*."""
    return _os_reader() is not None and not _env_names_proxy(env, keys)


def os_bypassed(url: str, env: dict[str, str]) -> bool:
    """Check the snapshot's bypass plus the OS bypass without reading ``os.environ``."""
    checks: list[Callable[[str], bool]] = []
    if env:
        checks.append(lambda host: bool(urllib.request.proxy_bypass_environment(host, env)))  # type: ignore[attr-defined]
    os_bypass = _os_bypass()
    if os_bypass is not None:
        checks.append(os_bypass)
    return _host_matches(url, checks)


def _resolve_from_os(url: str, env: dict[str, str]) -> str | None:
    if os_bypassed(url, env):
        return None
    return _pick(env)


async def resolve_proxy_off_loop(url: str) -> str | None:
    """Resolve *url* while keeping environment reads on the event loop."""
    env = proxy_environment()
    if os_phase_needed(env):
        return await asyncio.to_thread(_resolve_from_os, url, env)
    if is_bypassed(url, env=env):
        return None
    return _pick(env)


def _os_reader() -> Callable[[], dict[str, str]] | None:
    """Return the Windows or macOS system-proxy reader, if this platform has one."""
    return getattr(urllib.request, "getproxies_registry", None) or getattr(
        urllib.request, "getproxies_macosx_sysconf", None
    )


def _scheme(proxy: str) -> str:
    try:
        parsed = urllib.parse.urlsplit(proxy)
        parsed.port  # validate the lazy port parser too
        return parsed.scheme.lower()
    except ValueError:
        return ""


def is_bypassed(
    url: str,
    keys: tuple[str, ...] = HTTP_PROXY_KEYS,
    *,
    env: dict[str, str] | None = None,
) -> bool:
    """Whether the environment or OS bypass names *url*'s host and port."""
    checks: list[Callable[[str], bool]] = [urllib.request.proxy_bypass]
    snapshot = proxy_environment() if env is None else env
    if not _env_names_proxy(snapshot, keys):
        os_bypass = _os_bypass()
        if os_bypass is not None:
            checks.append(os_bypass)
    return _host_matches(url, checks)


def _host_matches(url: str, checks: list[Callable[[str], bool]]) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname or ""
    except ValueError:
        return False
    if not host:
        return False
    default_port = 443 if parsed.scheme in ("https", "wss") else 80
    try:
        port = parsed.port or default_port
    except ValueError:
        port = default_port
    return any(check(candidate) for check in checks for candidate in (host, f"{host}:{port}"))


def _os_bypass() -> Callable[[str], bool] | None:
    """Return the Windows or macOS bypass matcher, if available."""
    return getattr(urllib.request, "proxy_bypass_registry", None) or getattr(
        urllib.request, "proxy_bypass_macosx_sysconf", None
    )


def proxy_for_url(proxy: str | None, url: str) -> str | None:
    """Return *proxy* for *url*, or direct when its environment bypass matches."""
    if proxy is None:
        return None
    try:
        parsed = urllib.parse.urlparse(url)
        port = parsed.port
    except ValueError:
        return proxy
    host = parsed.hostname or ""
    if not host:
        return proxy
    if port is None:
        port = 443 if parsed.scheme in ("https", "wss") else 80
    if urllib.request.proxy_bypass_environment(f"{host}:{port}"):  # type: ignore[attr-defined]
        return None
    return usable_proxy({"proxy": proxy}, ("proxy",), schemeless=True)
