"""The test-wide network guard (tests/conftest.py) blocks every way out, except in live tests."""

from __future__ import annotations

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


def test_urllib_cannot_reach_the_network() -> None:
    """The source-link check (resolve_url) uses urllib: it is blocked too."""
    with pytest.raises(NetworkBlockedError):
        urllib.request.urlopen("https://example.com/", timeout=1)


@pytest.mark.live
def test_live_tests_are_not_guarded() -> None:
    """Runs only with `-m live`: the guard leaves the real functions in place."""
    assert "NetworkBlockedError" not in repr(socket.getaddrinfo)
