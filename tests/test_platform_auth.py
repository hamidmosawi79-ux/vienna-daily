"""One-time set-up of Meta and TikTok uploads, with fakes (no browser, network or keyring)."""

from __future__ import annotations

import getpass
import hashlib
import json
import urllib.parse
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest

from vienna_daily.core import credentials
from vienna_daily.core.credentials import CredentialError
from vienna_daily.devtools import meta_auth, tiktok_auth
from vienna_daily.devtools.meta_auth import MetaAuthError, set_up
from vienna_daily.devtools.youtube_auth import Answer, AuthError
from vienna_daily.plugins.publisher.meta import MetaError
from vienna_daily.plugins.publisher.tiktok import TikTokError
from vienna_daily.plugins.publisher.youtube import Response


def ok(**data: Any) -> Response:
    return Response(200, {}, json.dumps(data).encode())


PAGE = {"id": "55", "name": "Vienna Daily", "access_token": "page-secret",
        "instagram_business_account": {"id": "1784"}}  # fmt: skip


def meta(pages: list[dict[str, Any]], page: Mapping[str, Any] = PAGE) -> Any:
    def send(method: str, url: str, headers: Any, body: Any, timeout: float) -> Response:
        if "oauth/access_token" in url:
            return ok(access_token="long-secret")
        assert headers["Authorization"] == "OAuth long-secret"
        return ok(data=pages) if "/me/accounts" in url else ok(**page)

    return send


def run_meta(send: Any, page: str | None = None) -> tuple[dict[str, str], str]:
    stored: dict[str, str] = {}
    shown: list[str] = []
    set_up("app", "app-secret", "user-secret", page, send, stored.__setitem__, shown.append)
    return stored, "\n".join(shown)


def test_meta_stores_the_page_token_and_both_ids() -> None:
    stored, shown = run_meta(meta([{"id": "55", "name": "Vienna Daily"}]))
    assert stored == {"META_PAGE_TOKEN": "page-secret", "FACEBOOK_PAGE_ID": "55",
                      "INSTAGRAM_USER_ID": "1784"}  # fmt: skip
    assert "secret" not in shown


def test_meta_without_a_linked_instagram_says_so() -> None:
    page = {k: v for k, v in PAGE.items() if k != "instagram_business_account"}
    stored, shown = run_meta(meta([], page), page="55")
    assert "INSTAGRAM_USER_ID" not in stored and "No Instagram account" in shown


def test_meta_asks_which_page() -> None:
    with pytest.raises(MetaAuthError, match="1 = A; 2 = B"):
        run_meta(meta([{"id": "1", "name": "A"}, {"id": "2", "name": "B"}]))
    with pytest.raises(MetaAuthError, match="no Facebook Page"):
        run_meta(meta([]))


def test_meta_errors_show_no_secret() -> None:
    def refuse(*args: Any) -> Response:
        return Response(400, {}, b'{"error": {"code": 190, "message": "expired"}}')

    with pytest.raises(MetaError, match="code 190"):
        run_meta(refuse)

    def locked(name: str, value: str) -> None:
        raise RuntimeError(value)

    with pytest.raises(MetaAuthError, match="refused META_PAGE_TOKEN") as error:
        set_up("a", "s", "u", "55", meta([]), locked, lambda text: None)
    assert "page-secret" not in str(error.value)


def test_meta_main(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(meta_auth, "load_config", lambda: None)
    monkeypatch.setattr(meta_auth, "read_credential", lambda config, name: f"v-{name}")
    monkeypatch.setattr(getpass, "getpass", lambda prompt: " ")
    assert meta_auth.main([]) == 1
    assert "no token was given" in capsys.readouterr().err
    seen: list[Any] = []
    monkeypatch.setattr(getpass, "getpass", lambda prompt: "user-token")
    monkeypatch.setattr(meta_auth, "set_up", lambda *args: seen.append(args))
    assert meta_auth.main(["--page", "55"]) == 0
    assert seen == [("v-META_APP_ID", "v-META_APP_SECRET", "user-token", "55")]

    def fail(*args: Any) -> None:
        raise MetaAuthError("broken user-token")

    monkeypatch.setattr(meta_auth, "set_up", fail)
    assert meta_auth.main([]) == 1
    assert "user-token" not in capsys.readouterr().err


class TikTok:
    def __init__(self, token: Response, answer: Any = None) -> None:
        self.token, self.answer = token, answer
        self.query: dict[str, str] = {}
        self.posted: dict[str, str] = {}
        self.stored: dict[str, str] = {}
        self.shown: list[str] = []

    def reply(self, timeout: float) -> Answer | None:
        if self.answer is None:
            return Answer("the-code", self.query["state"], "")
        found = self.answer(self.query)
        assert found is None or isinstance(found, Answer)
        return found

    def open(self, url: str) -> None:
        self.query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))

    def send(self, method: str, url: str, headers: Any, body: bytes | None, t: float) -> Response:
        self.posted = dict(urllib.parse.parse_qsl((body or b"").decode()))
        return self.token

    def run(self, direct: bool = False, store: Any = None) -> None:
        tiktok_auth.authorize(
            "key", "secret", direct, lambda: (50123, self.reply), self.open, self.send,
            store or self.stored.__setitem__, self.shown.append, 1.0,
        )  # fmt: skip


GRANTED = ok(refresh_token="rt-secret", access_token="a", scope="user.info.basic,video.upload")


def test_tiktok_stores_the_refresh_token() -> None:
    flow = TikTok(GRANTED)
    flow.run()
    assert flow.stored == {"TIKTOK_REFRESH_TOKEN": "rt-secret"}
    assert flow.query["scope"] == "user.info.basic,video.upload"
    assert flow.query["redirect_uri"] == flow.posted["redirect_uri"]
    assert flow.query["redirect_uri"] == "http://127.0.0.1:50123/callback/"
    verifier = flow.posted["code_verifier"]  # TikTok's desktop PKCE: hex, not base64url
    assert flow.query["code_challenge"] == hashlib.sha256(verifier.encode()).hexdigest()
    assert "rt-secret" not in "\n".join(flow.shown)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (lambda q: None, "no answer"),
        (lambda q: Answer("", q["state"], "access_denied"), "access_denied"),
        (lambda q: Answer("c", "other", ""), "state does not match"),
        (lambda q: Answer("", q["state"], ""), "holds no code"),
    ],
)
def test_tiktok_refusals_store_nothing(answer: Any, message: str) -> None:
    flow = TikTok(GRANTED, answer)
    with pytest.raises(AuthError, match=message):
        flow.run()
    assert flow.stored == {}


def test_tiktok_token_problems() -> None:
    with pytest.raises(AuthError, match=r"did not grant video\.publish"):
        TikTok(GRANTED).run(direct=True)
    with pytest.raises(TikTokError, match="invalid_request"):
        TikTok(Response(400, {}, b'{"error": "invalid_request"}')).run()

    def locked(name: str, value: str) -> None:
        raise RuntimeError(value)

    with pytest.raises(AuthError, match="nothing was stored") as error:
        TikTok(GRANTED).run(store=locked)
    assert "rt-secret" not in str(error.value)


def test_tiktok_main(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    in_env = SimpleNamespace(secrets={"TIKTOK_REFRESH_TOKEN": "x"})
    monkeypatch.setattr(tiktok_auth, "load_config", lambda: in_env)
    assert tiktok_auth.main([]) == 1
    assert "remove it there" in capsys.readouterr().err
    monkeypatch.setattr(tiktok_auth, "load_config", lambda: SimpleNamespace(secrets={}))
    monkeypatch.setattr(tiktok_auth, "read_credential", lambda config, name: name)
    seen: list[Any] = []
    monkeypatch.setattr(tiktok_auth, "authorize", lambda *args: seen.append(args))
    assert tiktok_auth.main(["--direct"]) == 0
    assert seen == [("TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET", True)]

    def missing(config: Any, name: str) -> str:
        raise CredentialError(f"Credential '{name}' is not set")

    monkeypatch.setattr(tiktok_auth, "read_credential", missing)
    assert tiktok_auth.main([]) == 1
    assert "TIKTOK_CLIENT_KEY" in capsys.readouterr().err


def test_store_credential_uses_the_projects_keyring_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import keyring

    seen: list[tuple[str, str, str]] = []
    monkeypatch.setattr(keyring, "set_password", lambda *args: seen.append(args))
    credentials.store_credential("NAME", "value")
    assert seen == [("vienna-daily", "NAME", "value")]


def test_the_exchange_error_hides_the_user_token_before_cutting() -> None:
    token = "EAAB" + "k9Lm" * 60
    body = json.dumps({"error": {"code": 190, "message": f"Malformed {token}"}}).encode()
    with pytest.raises(MetaError) as error:
        set_up("a", "s-secret", token, "55", lambda *a: Response(400, {}, body))
    assert token[:20] not in str(error.value)
