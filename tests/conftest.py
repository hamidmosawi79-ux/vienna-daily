"""Test-wide guard: unit tests never use the network (Stage 5.5 item 5).

Every test except those marked `live` runs with outgoing socket connections and DNS lookups
disabled. A test that tries to reach the network fails with NetworkBlockedError, naming the
address, instead of silently calling a real API (and spending tokens) or depending on a
server being up. Gemini is tested with fakes and recorded responses (tests/fixtures/gemini).
"""

from __future__ import annotations

import ipaddress
import socket
from pathlib import Path
from typing import Any

import pytest


class NetworkBlockedError(RuntimeError):
    """A unit test tried to use the network."""


def _is_loopback(target: Any) -> bool:
    """True for a (host, port, ...) address on this machine (127.0.0.0/8, ::1). On Windows,
    asyncio's event loop needs such a connection internally (socket.socketpair fallback)."""
    if not isinstance(target, tuple) or not target or not isinstance(target[0], str):
        return False
    try:
        return ipaddress.ip_address(target[0]).is_loopback
    except ValueError:
        return False


def _blocked(what: str, original: Any = None) -> Any:
    """A replacement that refuses everything except, if `original` is given, a loopback
    address (which it passes on to `original`)."""

    def refuse(*args: Any, **kwargs: Any) -> Any:
        target = next((a for a in args if not isinstance(a, socket.socket)), None)
        if original is not None and _is_loopback(target):
            return original(*args, **kwargs)
        raise NetworkBlockedError(
            f"unit tests must not use the network ({what} {target!r}); "
            "use a fake or a recorded response, or mark the test `live`"
        )

    return refuse


@pytest.fixture(autouse=True)
def _no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") is not None:
        return
    sock = socket.socket
    monkeypatch.setattr(sock, "connect", _blocked("connect to", sock.connect))
    monkeypatch.setattr(sock, "connect_ex", _blocked("connect to", sock.connect_ex))
    monkeypatch.setattr(sock, "sendto", _blocked("send to"))
    monkeypatch.setattr(socket, "create_connection", _blocked("connect to"))
    for lookup in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        monkeypatch.setattr(socket, lookup, _blocked("look up"))


@pytest.fixture(autouse=True)
def _own_job_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No test ever sees or takes the real heavy-job lock (core/job_lock), nor inherits a
    lock token from a menu that started pytest."""
    monkeypatch.setenv("VIENNA_DAILY_JOB_LOCK_DIR", str(tmp_path / "job-lock"))
    monkeypatch.delenv("VIENNA_DAILY_JOB_TOKEN", raising=False)
