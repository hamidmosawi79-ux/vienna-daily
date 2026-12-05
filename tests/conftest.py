"""Test-wide guard: unit tests never use the network (Stage 5.5 item 5).

Every test except those marked `live` runs with outgoing socket connections and DNS lookups
disabled. A test that tries to reach the network fails with NetworkBlockedError, naming the
address, instead of silently calling a real API (and spending tokens) or depending on a
server being up. Gemini is tested with fakes and recorded responses (tests/fixtures/gemini).
"""

from __future__ import annotations

import socket
from typing import Any

import pytest


class NetworkBlockedError(RuntimeError):
    """A unit test tried to use the network."""


def _blocked(what: str) -> Any:
    def refuse(*args: Any, **_: Any) -> Any:
        target = next((a for a in args if not isinstance(a, socket.socket)), None)
        raise NetworkBlockedError(
            f"unit tests must not use the network ({what} {target!r}); "
            "use a fake or a recorded response, or mark the test `live`"
        )

    return refuse


@pytest.fixture(autouse=True)
def _no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") is not None:
        return
    monkeypatch.setattr(socket.socket, "connect", _blocked("connect to"))
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked("connect to"))
    monkeypatch.setattr(socket, "getaddrinfo", _blocked("look up"))
    monkeypatch.setattr(socket, "create_connection", _blocked("connect to"))
