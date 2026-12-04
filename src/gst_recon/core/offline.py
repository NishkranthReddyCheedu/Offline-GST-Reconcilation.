"""Privacy guards: telemetry opt-outs and a socket-level network blocker.

`disable_telemetry()` sets the opt-out environment variables honoured by the
libraries we depend on. `network_guard()` patches the Python socket API so that
any outbound connection or DNS lookup raises `NetworkAccessError`. The
offline test runs the whole pipeline inside this guard; the CLI installs it by
default (`privacy.block_network`).
"""

from __future__ import annotations

import ipaddress
import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

TELEMETRY_ENV = {
    # Streamlit usage statistics (also set in .streamlit/config.toml)
    "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    # Hugging Face hub: never phone home, never download at runtime
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TRANSFORMERS_OFFLINE": "1",
    # Generic opt-out respected by several tools
    "DO_NOT_TRACK": "1",
}


def disable_telemetry() -> None:
    """Set telemetry opt-out variables (does not override explicit settings)."""
    for key, value in TELEMETRY_ENV.items():
        os.environ.setdefault(key, value)


class NetworkAccessError(RuntimeError):
    """Raised when code attempts network access while the guard is active."""


def _is_loopback(host: Any) -> bool:
    if not isinstance(host, str):
        return False
    if host in {"localhost", "localhost.localdomain"}:
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


@contextmanager
def network_guard(allow_loopback: bool = False) -> Iterator[list[str]]:
    """Block outbound network access for the duration of the context.

    Yields a list that records every blocked attempt, so tests can assert both
    that an error was raised and that nothing slipped through silently.
    Unix-domain sockets (used by multiprocessing) are always allowed.
    """
    attempts: list[str] = []
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_sendto = socket.socket.sendto
    orig_create_connection = socket.create_connection
    orig_getaddrinfo = socket.getaddrinfo
    orig_gethostbyname = socket.gethostbyname

    def _check(sock: socket.socket | None, address: Any, what: str) -> None:
        if sock is not None and sock.family == getattr(socket, "AF_UNIX", object()):
            return
        host = address[0] if isinstance(address, tuple) and address else address
        if allow_loopback and _is_loopback(host):
            return
        attempts.append(f"{what}:{address!r}")
        raise NetworkAccessError(f"network access blocked ({what} to {address!r})")

    def connect(self: socket.socket, address: Any) -> Any:
        _check(self, address, "connect")
        return orig_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> Any:
        _check(self, address, "connect_ex")
        return orig_connect_ex(self, address)

    def sendto(self: socket.socket, data: Any, *args: Any) -> Any:
        _check(self, args[-1] if args else None, "sendto")
        return orig_sendto(self, data, *args)

    def create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        _check(None, address, "create_connection")
        return orig_create_connection(address, *args, **kwargs)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host is not None:
            _check(None, (host,), "getaddrinfo")
        return orig_getaddrinfo(host, *args, **kwargs)

    def gethostbyname(host: str) -> str:
        _check(None, (host,), "gethostbyname")
        return orig_gethostbyname(host)

    socket.socket.connect = connect  # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = sendto  # type: ignore[method-assign]
    socket.create_connection = create_connection  # type: ignore[assignment]
    socket.getaddrinfo = getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = gethostbyname  # type: ignore[assignment]
    try:
        yield attempts
    finally:
        socket.socket.connect = orig_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = orig_connect_ex  # type: ignore[method-assign]
        socket.socket.sendto = orig_sendto  # type: ignore[method-assign]
        socket.create_connection = orig_create_connection  # type: ignore[assignment]
        socket.getaddrinfo = orig_getaddrinfo  # type: ignore[assignment]
        socket.gethostbyname = orig_gethostbyname  # type: ignore[assignment]
