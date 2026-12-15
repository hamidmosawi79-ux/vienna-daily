"""One-time YouTube authorisation: the OAuth flow with fakes (no browser, no network)."""

from __future__ import annotations

import json
import threading
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from vienna_daily.devtools import youtube_auth
from vienna_daily.devtools.youtube_auth import Answer, AuthError, authorize
from vienna_daily.plugins.publisher.youtube import TOKEN_URL, Response


class Flow:
    """Plays Google: the consent page answers through `answer`, the token endpoint `token`."""

    def __init__(self, answer: Callable[[dict[str, str]], Answer | None], token: Response) -> None:
        self.answer = answer
        self.token = token
        self.query: dict[str, str] = {}
        self.posts: list[dict[str, str]] = []
        self.stored: dict[str, str] = {}
        self.shown: list[str] = []

    def receiver(self) -> tuple[int, Callable[[float], Answer | None]]:
        return 50123, lambda timeout: self.answer(self.query)

    def open_browser(self, url: str) -> None:
        self.query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))

    def transport(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes | None, t: float
    ) -> Response:
        assert (method, url) == ("POST", TOKEN_URL)
        self.posts.append(dict(urllib.parse.parse_qsl((body or b"").decode())))
        return self.token

    def run(self) -> None:
        authorize(
            "cid",
            "csecret",
            receiver=self.receiver,
            open_browser=self.open_browser,
            transport=self.transport,
            store=self.stored.__setitem__,
            show=self.shown.append,
            timeout=1.0,
        )


GOOD_TOKEN = Response(200, {}, json.dumps({"refresh_token": "rt-secret"}).encode())


def good_answer(query: dict[str, str]) -> Answer:
    return Answer(code="the-code", state=query["state"], error="")


def test_the_flow_stores_the_refresh_token_and_never_shows_it() -> None:
    flow = Flow(good_answer, GOOD_TOKEN)
    flow.run()
    assert flow.stored == {"YOUTUBE_REFRESH_TOKEN": "rt-secret"}
    assert not any("rt-secret" in line for line in flow.shown)
    q = flow.query
    assert q["scope"] == "https://www.googleapis.com/auth/youtube.upload"
    assert q["redirect_uri"] == "http://127.0.0.1:50123"
    assert (q["access_type"], q["prompt"], q["code_challenge_method"]) == (
        "offline",
        "consent",
        "S256",
    )
    (post,) = flow.posts
    assert post["code"] == "the-code"
    assert post["grant_type"] == "authorization_code"
    assert post["redirect_uri"] == "http://127.0.0.1:50123"
    import base64
    import hashlib

    digest = hashlib.sha256(post["code_verifier"].encode()).digest()
    assert base64.urlsafe_b64encode(digest).decode().rstrip("=") == q["code_challenge"]


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (lambda q: None, "no answer"),
        (lambda q: Answer("", q["state"], "access_denied"), "access_denied"),
        (lambda q: Answer("c", "forged", ""), "state does not match"),
        (lambda q: Answer("", q["state"], ""), "no code"),
    ],
)
def test_a_bad_answer_stores_nothing(
    answer: Callable[[dict[str, str]], Answer | None], message: str
) -> None:
    flow = Flow(answer, GOOD_TOKEN)
    with pytest.raises(AuthError, match=message):
        flow.run()
    assert flow.stored == {}
    assert flow.posts == []


@pytest.mark.parametrize(
    ("token", "message"),
    [
        (Response(400, {}, b'{"error": "invalid_grant"}'), "invalid_grant"),
        (Response(200, {}, b'{"access_token": "only"}'), "no refresh token"),
    ],
)
def test_a_bad_exchange_stores_nothing(token: Response, message: str) -> None:
    flow = Flow(good_answer, token)
    with pytest.raises(AuthError, match=message):
        flow.run()
    assert flow.stored == {}


def test_parse_answer_reads_the_redirect() -> None:
    assert youtube_auth.parse_answer("/?code=c1&state=s1") == Answer("c1", "s1", "")
    assert youtube_auth.parse_answer("/?error=access_denied") == Answer("", "", "access_denied")
    assert youtube_auth.parse_answer("/") == Answer("", "", "")


# The receiver listens on 127.0.0.1: the unit-test network guard blocks it, so these run
# only with `pytest -m live` (no external service is called).
@pytest.mark.live
def test_the_loopback_receiver_reads_one_redirect() -> None:
    port, wait = youtube_auth.loopback_receiver()
    result: list[Answer | None] = []
    thread = threading.Thread(target=lambda: result.append(wait(5.0)))
    thread.start()
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/?code=c1&state=s1", timeout=5) as r:
        assert b"close this tab" in r.read()
    thread.join(10)
    assert result == [Answer(code="c1", state="s1", error="")]


@pytest.mark.live
def test_the_loopback_receiver_times_out() -> None:
    _, wait = youtube_auth.loopback_receiver()
    assert wait(0.1) is None


def test_main_reports_a_missing_client_without_values(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from vienna_daily.core.credentials import CredentialError

    def missing(config: Any, name: str) -> str:
        raise CredentialError(f"Credential '{name}' is not set")

    monkeypatch.setattr(youtube_auth, "read_credential", missing)
    assert youtube_auth.main([]) == 1
    assert "YOUTUBE_CLIENT_ID" in capsys.readouterr().err


def test_main_redacts_the_client_values(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(youtube_auth, "read_credential", lambda c, n: f"value-of-{n}")

    def fails(client_id: str, client_secret: str) -> None:
        raise AuthError(f"bad {client_id} {client_secret}")

    monkeypatch.setattr(youtube_auth, "authorize", fails)
    assert youtube_auth.main([]) == 1
    err = capsys.readouterr().err
    assert "value-of-" not in err
    assert "***" in err


def test_main_runs_the_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(youtube_auth, "read_credential", lambda c, n: n.lower())
    monkeypatch.setattr(youtube_auth, "authorize", lambda i, s: calls.append((i, s)))
    assert youtube_auth.main([]) == 0
    assert calls == [("youtube_client_id", "youtube_client_secret")]


def test_the_token_goes_to_the_credential_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    import keyring

    stored: list[tuple[str, str, str]] = []
    monkeypatch.setattr(keyring, "set_password", lambda *args: stored.append(args))
    youtube_auth._keyring_set("YOUTUBE_REFRESH_TOKEN", "rt")
    assert stored == [("vienna-daily", "YOUTUBE_REFRESH_TOKEN", "rt")]


def test_a_refused_credential_store_is_an_auth_error() -> None:
    flow = Flow(good_answer, GOOD_TOKEN)

    def refuse(name: str, value: str) -> None:
        raise RuntimeError(f"keyring broke holding {value}")

    with pytest.raises(AuthError, match="refused the token") as caught:
        authorize("cid", "cs", flow.receiver, flow.open_browser, flow.transport, refuse,
                  flow.shown.append, 1.0)  # fmt: skip
    assert "rt-secret" not in str(caught.value)
