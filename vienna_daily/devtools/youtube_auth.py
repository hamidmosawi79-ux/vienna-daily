"""One-time YouTube authorisation: makes YOUTUBE_REFRESH_TOKEN for the YouTube publisher.

    python -m vienna_daily.devtools.youtube_auth

Run by the lead, once per channel (and again if Google revokes the token). Needs
YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET in .env or the Windows Credential Manager: a
"Desktop app" OAuth client of a Google Cloud project with the YouTube Data API v3 enabled.

It opens Google's consent page in the browser (official OAuth 2.0 for installed apps, with
PKCE and a one-time state; scope youtube.upload only: it can upload, not delete or read),
receives the answer on a loopback address of this PC, exchanges the code, and stores the
refresh token in the Windows Credential Manager (service "vienna-daily", user
"YOUTUBE_REFRESH_TOKEN"). The token is never printed, logged or written to a file.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import secrets
import sys
import threading
import urllib.parse
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass

from vienna_daily.core.config import ConfigError, load_config
from vienna_daily.core.credentials import (
    KEYRING_SERVICE,
    CredentialError,
    read_credential,
    redact,
)
from vienna_daily.plugins.publisher.youtube import (
    SCOPE,
    TOKEN_URL,
    Transport,
    YouTubeError,
    api_error,
    json_answer,
    urllib_transport,
)

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_NAME = "YOUTUBE_REFRESH_TOKEN"
WAIT_SECONDS = 300.0


class AuthError(Exception):
    """The authorisation did not finish (the message holds no secret)."""


@dataclass(frozen=True)
class Answer:
    code: str
    state: str
    error: str


# Starts listening; returns (port, a function that waits that many seconds for the answer).
Receiver = Callable[[], tuple[int, Callable[[float], Answer | None]]]


def parse_answer(path: str) -> Answer:
    """Google's redirect `/?code=...&state=...` (or `?error=...`) as an Answer."""
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(path).query)
    return Answer(
        code=query.get("code", [""])[0],
        state=query.get("state", [""])[0],
        error=query.get("error", [""])[0],
    )


def loopback_receiver() -> tuple[int, Callable[[float], Answer | None]]:
    """Listen on 127.0.0.1 (a free port) for Google's one redirect."""
    answers: list[Answer] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            answers.append(parse_answer(self.path))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Vienna Daily: you can close this tab and return to the terminal.")

        def log_message(self, format: str, *args: object) -> None:
            return  # the query holds the code: never logged

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)

    def wait(timeout: float) -> Answer | None:
        server.timeout = timeout
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        thread.join(timeout + 1)
        server.server_close()
        return answers[0] if answers else None

    return server.server_address[1], wait


def _keyring_set(name: str, value: str) -> None:
    import keyring

    keyring.set_password(KEYRING_SERVICE, name, value)


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    return verifier, challenge.decode("ascii").rstrip("=")


def authorize(
    client_id: str,
    client_secret: str,
    receiver: Receiver = loopback_receiver,
    open_browser: Callable[[str], object] = webbrowser.open,
    transport: Transport = urllib_transport,
    store: Callable[[str, str], None] = _keyring_set,
    show: Callable[[str], None] = print,
    timeout: float = WAIT_SECONDS,
) -> None:
    """The whole flow; stores the refresh token, returns nothing about it."""
    port, wait = receiver()
    redirect = f"http://127.0.0.1:{port}"
    verifier, challenge = _pkce()
    state = secrets.token_urlsafe(24)
    url = (
        AUTH_URL
        + "?"
        + urllib.parse.urlencode(
            {
                "client_id": client_id,
                "redirect_uri": redirect,
                "response_type": "code",
                "scope": SCOPE,
                "access_type": "offline",
                "prompt": "consent",
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
    )
    show("Opening Google's consent page. Sign in with the channel's Google account.")
    show(f"If no browser opens, paste this address into one:\n{url}")
    open_browser(url)
    answer = wait(timeout)
    if answer is None:
        raise AuthError(f"no answer from Google within {int(timeout)} s")
    if answer.error:
        raise AuthError(f"Google refused the authorisation ({answer.error})")
    if not secrets.compare_digest(answer.state, state):
        raise AuthError("the answer's state does not match this request; nothing was stored")
    if not answer.code:
        raise AuthError("the answer holds no code")
    body = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "code": answer.code,
            "code_verifier": verifier,
            "grant_type": "authorization_code",
            "redirect_uri": redirect,
        }
    ).encode("ascii")
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    response = transport("POST", TOKEN_URL, headers, body, 60.0)
    if response.status != 200:
        raise AuthError(str(api_error(response, "exchanging the code failed")))
    token = json_answer(response, "exchanging the code").get("refresh_token")
    if not isinstance(token, str) or not token:
        raise AuthError(
            "Google sent no refresh token; remove the app's access at "
            "https://myaccount.google.com/permissions and run this again"
        )
    try:
        store(TOKEN_NAME, token)
    except Exception as exc:  # keyring errors are not OSError; the token is never shown
        raise AuthError(
            f"the Windows Credential Manager refused the token ({type(exc).__name__}); "
            "nothing was stored: run this again"
        ) from None
    show(
        f"Stored {TOKEN_NAME} in the Windows Credential Manager (service '{KEYRING_SERVICE}'). "
        "The token was not shown."
    )


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.youtube_auth",
        description="Authorise YouTube uploads once; stores the refresh token in the "
        "Windows Credential Manager.",
    ).parse_args(argv)
    client_id = client_secret = ""
    try:
        config = load_config()
        client_id = read_credential(config, "YOUTUBE_CLIENT_ID")
        client_secret = read_credential(config, "YOUTUBE_CLIENT_SECRET")
        authorize(client_id, client_secret)
    except (AuthError, ConfigError, CredentialError, YouTubeError, OSError) as exc:
        message = redact(f"{type(exc).__name__}: {exc}", (client_id, client_secret))
        print(f"error: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
