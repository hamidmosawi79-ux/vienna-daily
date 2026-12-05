"""The test-wide network guard (tests/conftest.py) blocks every way out, except in live tests."""

from __future__ import annotations

import asyncio
import socket
import urllib.request

import pytest
from conftest import NetworkBlockedError


def test_a_socket_connection_is_refused() -> None:
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
        pytest.raises(NetworkBlockedError, match="must not use the network"),
    ):
        sock.connect(("203.0.113.1", 443))  # TEST-NET-3: never routed anyway


def test_connect_ex_and_create_connection_are_refused() -> None:
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
        pytest.raises(NetworkBlockedError),
    ):
        sock.connect_ex(("203.0.113.1", 443))
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("203.0.113.1", 443), timeout=1)


def test_a_dns_lookup_is_refused() -> None:
    with pytest.raises(NetworkBlockedError, match="look up"):
        socket.getaddrinfo("example.com", 443)


def test_every_dns_lookup_and_udp_send_is_refused() -> None:
    for lookup in (socket.gethostbyname, socket.gethostbyname_ex, socket.gethostbyaddr):
        with pytest.raises(NetworkBlockedError):
            lookup("example.com")
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp,
        pytest.raises(NetworkBlockedError, match="send to"),
    ):
        udp.sendto(b"x", ("203.0.113.1", 53))


def test_loopback_stays_usable_for_asyncio() -> None:
    """Windows asyncio connects to 127.0.0.1 internally; the guard must allow that."""
    assert asyncio.run(_answer()) == 42
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
            client.connect(server.getsockname())  # loopback: allowed


async def _answer() -> int:
    await asyncio.sleep(0)
    return 42


def test_urllib_cannot_reach_the_network() -> None:
    """The source-link check (resolve_url) uses urllib: it is blocked too."""
    with pytest.raises(NetworkBlockedError):
        urllib.request.urlopen("https://example.com/", timeout=1)


@pytest.mark.live
def test_live_tests_are_not_guarded() -> None:
    """Runs only with `-m live`: the guard leaves the real functions in place."""
    assert "NetworkBlockedError" not in repr(socket.getaddrinfo)
