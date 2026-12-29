"""Env-proxy routing for the LLM SDK clients, with a direct fallback when the proxy is down.

Hosts route outbound LLM traffic through an HTTP egress proxy with ``HTTPS_PROXY`` /
``NO_PROXY``. If that proxy goes down, every LLM call fails even though the provider is
reachable directly. :func:`env_proxy_http_client` builds the SDK's httpx client with the
same env-proxy routing httpx applies by default (``HTTP(S)_PROXY`` / ``ALL_PROXY`` /
``NO_PROXY``), plus one rule: when connecting to the proxy fails and a short TCP probe
confirms the proxy itself is unreachable, the request goes direct, and requests keep going
direct for ``DOWN_TTL_S`` seconds before the proxy is tried again.

Only "the proxy can't be reached" triggers the fallback. If the proxy answers, its answer
stands: a refused ``CONNECT`` (``httpx.ProxyError``), an error status, or a connect failure
past a live proxy (the probe succeeds) is raised exactly as before.

On by default. ``POWER_LOOP_PROXY_FALLBACK=0`` turns it off (the SDK builds its own client
and env proxies apply as before). Without a proxy in the environment nothing changes.

The transports are built from the httpx package the SDK client is built on: openai>=3 and
anthropic>=1 ship on ``httpx2`` (same API, separate package), older SDKs on ``httpx``. A
transport from the other package fails on the first request (its request stream type differs).
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
import os
import socket
import time
from types import ModuleType, TracebackType
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)


def _default_httpx_package() -> ModuleType | None:
    """Return whichever httpx package (``httpx2`` or ``httpx``) is installed, or None."""
    for name in ("httpx2", "httpx"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


_DEFAULT_HTTPX: ModuleType | None = _default_httpx_package()

if TYPE_CHECKING:

    class _AsyncBaseTransport:
        async def __aenter__(self) -> Any: ...

        async def __aexit__(
            self,
            exc_type: type[BaseException] | None = None,
            exc_value: BaseException | None = None,
            traceback: TracebackType | None = None,
        ) -> None: ...

        async def handle_async_request(self, request: Any) -> Any: ...

        async def aclose(self) -> None: ...
else:
    _AsyncBaseTransport = (
        getattr(_DEFAULT_HTTPX, "AsyncBaseTransport", object)
        if _DEFAULT_HTTPX is not None
        else object
    )

ENV_SWITCH = "POWER_LOOP_PROXY_FALLBACK"
DOWN_TTL_S = 30.0
PROBE_TIMEOUT_S = 2.0

# The OpenAI and Anthropic SDKs use these limits for their default clients; a client built
# with an explicit transport has to pass them to the transport itself.
_MAX_CONNECTIONS, _MAX_KEEPALIVE = 1000, 100

# proxy url -> time.monotonic() until which requests skip it; shared by every client in the
# process, so one confirmed outage is not re-detected per LLM service.
_down_until: dict[str, float] = {}


def fallback_enabled() -> bool:
    return (os.getenv(ENV_SWITCH) or "1").strip().lower() not in {"0", "false", "no", "off"}


def _keepalive_socket_options() -> list[tuple[int, int, int]]:
    """TCP keepalive like the Anthropic SDK's default transport (long streams through proxies)."""
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 60), ("TCP_KEEPCNT", 5)):
        opt = getattr(socket, name, None)
        if opt is not None:
            options.append((socket.IPPROTO_TCP, opt, value))
    return options


_PROXY_ENV_KEYS = (
    "ALL_PROXY",
    "all_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
)


def normalize_proxy_url_scheme(url: str) -> str:
    text = (url or "").strip()
    if text.lower().startswith("socks://"):
        # httpx/openai/anthropic expect socks5://, not socks://.
        return f"socks5://{text[len('socks://'):]}"
    return text


def normalize_proxy_env_inplace() -> None:
    for key in _PROXY_ENV_KEYS:
        value = os.environ.get(key)
        if not value:
            continue
        normalized = normalize_proxy_url_scheme(value)
        if normalized != value:
            os.environ[key] = normalized
            logger.info("Normalized proxy env %s from socks:// to socks5://", key)


def httpx_timeout(client_cls: type[Any], timeout_s: float) -> Any:
    """Build a Timeout from ``client_cls``'s httpx package with a bounded connect timeout.

    Passing a scalar float sets connect=read=write=pool=timeout_s (e.g. 180s or 600s),
    which prevents ProxyFallbackTransport from detecting a blackholed proxy quickly.
    """
    total = float(timeout_s)
    hx = _httpx_package(client_cls)
    return hx.Timeout(total, connect=min(10.0, total))


def _httpx_package(client_cls: type) -> ModuleType:
    """The httpx package (``httpx`` or ``httpx2``) that ``client_cls`` is built on."""
    for base in client_cls.__mro__:
        root = base.__module__.split(".")[0]
        if root.startswith("httpx"):
            return importlib.import_module(root)
    pkg = _default_httpx_package()
    if pkg is None:
        raise ImportError("Neither 'httpx2' nor 'httpx' is installed")
    return pkg


def _env_proxy_map(hx: ModuleType) -> dict[str, str | None]:
    """httpx's own reading of the proxy env (pattern -> proxy url, or None for NO_PROXY)."""
    try:
        get_environment_proxies = importlib.import_module(f"{hx.__name__}._utils").get_environment_proxies
    except (ImportError, AttributeError):  # pragma: no cover - moved; fall back to the SDK default client
        return {}
    result: dict[str, str | None] = get_environment_proxies()
    return result


def _redact(proxy_url: str) -> str:
    parts = urlsplit(proxy_url)
    host = parts.hostname or ""
    return f"{parts.scheme}://{host}:{parts.port}" if parts.port else f"{parts.scheme}://{host}"


async def _proxy_reachable(proxy_url: str) -> bool:
    parts = urlsplit(proxy_url)
    if not parts.hostname:
        return False
    default_port = 443 if parts.scheme == "https" else 1080 if parts.scheme.startswith("socks") else 80
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(parts.hostname, parts.port or default_port), PROBE_TIMEOUT_S
        )
    except (OSError, TimeoutError):
        return False
    writer.close()
    with contextlib.suppress(Exception):
        await writer.wait_closed()
    return True


class ProxyFallbackTransport(_AsyncBaseTransport):
    """Send through ``proxy_url``; if the proxy is unreachable, send through ``direct``.

    ``hx`` is the httpx package of the client this transport is mounted on (see module doc).
    """

    def __init__(
        self,
        proxy_url: str,
        direct: Any,
        *,
        hx: ModuleType | None = None,
        **transport_kwargs: Any,
    ) -> None:
        resolved_hx = hx if hx is not None else _default_httpx_package()
        if resolved_hx is None:
            raise ImportError("Neither 'httpx2' nor 'httpx' is installed")
        self.proxy_url = proxy_url
        self._connect_errors = (resolved_hx.ConnectError, resolved_hx.ConnectTimeout)
        self._proxied = resolved_hx.AsyncHTTPTransport(proxy=proxy_url, **transport_kwargs)
        self._direct = direct

    async def __aenter__(self) -> ProxyFallbackTransport:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        await self.aclose()

    async def handle_async_request(self, request: Any) -> Any:
        if time.monotonic() < _down_until.get(self.proxy_url, 0.0):
            return await self._direct.handle_async_request(request)
        try:
            return await self._proxied.handle_async_request(request)
        except self._connect_errors as exc:
            # Nothing reached the provider yet. Fall back only if the proxy itself is gone; a
            # failure past a live proxy (e.g. the upstream TLS handshake) is the proxy's answer.
            if await _proxy_reachable(self.proxy_url):
                raise
            _down_until[self.proxy_url] = time.monotonic() + DOWN_TTL_S
            logger.warning(
                "proxy %s unreachable (%s: %s); LLM requests go direct for the next %ds",
                _redact(self.proxy_url),
                type(exc).__name__,
                exc,
                int(DOWN_TTL_S),
            )
            return await self._direct.handle_async_request(request)

    async def aclose(self) -> None:
        # The direct transport is the client's own transport; the client closes it.
        await self._proxied.aclose()


def env_proxy_http_client(client_cls: type[Any]) -> Any | None:
    """An SDK http client (``client_cls`` = the SDK's ``DefaultAsyncHttpxClient``) with the fallback.

    Returns None — meaning "let the SDK build its default client" — when the fallback is
    switched off or no proxy is set in the environment.
    """
    if not fallback_enabled():
        return None
    hx = _httpx_package(client_cls)
    proxy_map = _env_proxy_map(hx)
    if not any(proxy_map.values()):
        return None
    transport_kwargs: dict[str, Any] = {
        "limits": hx.Limits(max_connections=_MAX_CONNECTIONS, max_keepalive_connections=_MAX_KEEPALIVE),
        "socket_options": _keepalive_socket_options(),
    }
    direct = hx.AsyncHTTPTransport(**transport_kwargs)
    by_url: dict[str, ProxyFallbackTransport] = {}
    mounts: dict[str, Any] = {}
    for pattern, url in proxy_map.items():
        if url is None:
            mounts[pattern] = None  # NO_PROXY entry: the client's own (direct) transport
            continue
        if url not in by_url:
            by_url[url] = ProxyFallbackTransport(url, direct, hx=hx, **transport_kwargs)
        mounts[pattern] = by_url[url]
    return client_cls(transport=direct, mounts=mounts)
