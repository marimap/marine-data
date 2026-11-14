"""Network-down handling for ``pool fetch`` (r22).

A DNS failure, an unreachable network or a refused connection means the machine is offline (sleep,
Wi-Fi drop), not that a unit is bad: it must not count towards the "25 consecutive failed units"
abort. :func:`is_network_down` classifies an exception (walking ``__cause__`` / ``__context__`` and
``URLError.reason``); :func:`wait_for_connectivity` blocks until a probe succeeds (every 60 s, at
most 6 h) and raises :class:`NetworkDownTimeout` after that.
"""

from __future__ import annotations

import errno
import socket
import urllib.error
from collections.abc import Callable

PROBE_INTERVAL_S = 60.0
MAX_WAIT_S = 6 * 3600.0
PROBE_HOST = "huggingface.co"

_DOWN_ERRNOS = frozenset(
    {
        errno.ENETUNREACH,
        errno.ENETDOWN,
        errno.EHOSTUNREACH,
        errno.ECONNREFUSED,
        errno.EADDRNOTAVAIL,
    }
)


class NetworkDownTimeout(RuntimeError):
    """Connectivity did not come back within ``MAX_WAIT_S``; the rows stay resumable."""


def _is_down_leaf(exc: BaseException, on_connect: bool) -> bool:
    if isinstance(exc, socket.gaierror | ConnectionRefusedError):
        return True
    if isinstance(exc, ConnectionResetError):
        return on_connect  # a reset while reading a body is a dropped stream, not "offline"
    return isinstance(exc, OSError) and exc.errno in _DOWN_ERRNOS


def is_network_down(exc: BaseException | None) -> bool:
    """True when ``exc`` (or its cause chain) says the machine could not reach the network."""
    seen = 0
    on_connect = False
    while exc is not None and seen < 10:
        if isinstance(exc, urllib.error.URLError) and not isinstance(exc, urllib.error.HTTPError):
            on_connect = True  # urllib wraps connect-phase errors in URLError(reason=...)
            reason = exc.reason
            if isinstance(reason, BaseException) and _is_down_leaf(reason, True):
                return True
        elif _is_down_leaf(exc, on_connect):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


def tcp_probe(host: str = PROBE_HOST, port: int = 443, timeout: float = 10.0) -> bool:
    """DNS + TCP connect, no request is sent (nothing is counted, nothing is downloaded)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_for_connectivity(
    probe: Callable[[], bool],
    sleep: Callable[[float], None],
    *,
    interval: float = PROBE_INTERVAL_S,
    max_wait: float = MAX_WAIT_S,
) -> float:
    """Probe every ``interval`` s until it succeeds; returns the seconds waited."""
    waited = 0.0
    while not probe():
        if waited >= max_wait:
            raise NetworkDownTimeout(f"network still down after {waited / 3600:.1f} h")
        sleep(interval)
        waited += interval
    return waited
