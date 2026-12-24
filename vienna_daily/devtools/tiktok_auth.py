"""One-time TikTok authorisation: makes TIKTOK_REFRESH_TOKEN for the TikTok publisher.

    python -m vienna_daily.devtools.tiktok_auth [--direct]

Run by the lead, once per account (and again when TikTok ends the token: after 180 days, or
when a renewed token could not be stored). Needs TIKTOK_CLIENT_KEY and TIKTOK_CLIENT_SECRET in
.env or the Windows Credential Manager: an app on developers.tiktok.com with Login Kit
(desktop, redirect URI http://127.0.0.1:*/callback/) and the Content Posting API.

Official Login Kit for Desktop: consent page in the browser, one-time state, PKCE (TikTok's
desktop variant: the challenge is the HEX SHA-256 of the verifier), answer on a loopback
address of this PC. Scope video.upload; --direct also asks for video.publish. The refresh token
goes to the Windows Credential Manager and is never printed, logged or written to a file.
"""

from __future__ import annotations

import argparse
import hashlib
import secrets
import sys
import urllib.parse
import webbrowser
from collections.abc import Callable

from vienna_daily.core.config import ConfigError, load_config
from vienna_daily.core.credentials import (
    CredentialError,
    read_credential,
    redact,
    store_credential,
)
from vienna_daily.devtools.youtube_auth import WAIT_SECONDS, AuthError, Receiver, loopback_receiver
from vienna_daily.plugins.publisher.tiktok import TOKEN_NAME, TOKEN_URL, TikTokError, token_answer
from vienna_daily.plugins.publisher.youtube import Transport, urllib_transport

AUTH_URL = "https://www.tiktok.com/v2/auth/authorize/"


def authorize(
    client_key: str,
    client_secret: str,
    direct: bool = False,
    receiver: Receiver = loopback_receiver,
    open_browser: Callable[[str], object] = webbrowser.open,
    transport: Transport = urllib_transport,
    store: Callable[[str, str], None] = store_credential,
    show: Callable[[str], None] = print,
    timeout: float = WAIT_SECONDS,
) -> None:
    """The whole flow; stores the refresh token, returns nothing about it."""
    needed = {"video.upload", "video.publish"} if direct else {"video.upload"}
    port, wait = receiver()
    redirect = f"http://127.0.0.1:{port}/callback/"
    verifier = secrets.token_urlsafe(64)
    state = secrets.token_urlsafe(24)
    url = (
        AUTH_URL
        + "?"
        + urllib.parse.urlencode(
            {
                "client_key": client_key,
                "scope": ",".join(["user.info.basic", *sorted(needed)]),
                "response_type": "code",
                "redirect_uri": redirect,
                "state": state,
                "code_challenge": hashlib.sha256(verifier.encode()).hexdigest(),
                "code_challenge_method": "S256",
            }
        )
    )
    show("Opening TikTok's consent page. Sign in with the account that posts the videos.")
    show(f"If no browser opens, paste this address into one:\n{url}")
    open_browser(url)
    answer = wait(timeout)
    if answer is None:
        raise AuthError(f"no answer from TikTok within {int(timeout)} s")
    if answer.error:
        raise AuthError(f"TikTok refused the authorisation ({answer.error})")
    if not secrets.compare_digest(answer.state, state):
        raise AuthError("the answer's state does not match this request; nothing was stored")
    if not answer.code:
        raise AuthError("the answer holds no code")
    body = urllib.parse.urlencode(
        {
            "client_key": client_key,
            "client_secret": client_secret,
            "code": answer.code,
            "code_verifier": verifier,
            "grant_type": "authorization_code",
            "redirect_uri": redirect,
        }
    ).encode("ascii")
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    data = token_answer(transport("POST", TOKEN_URL, headers, body, 60.0), "exchanging the code")
    missing = needed - set(str(data.get("scope", "")).split(","))
    if missing:
        raise AuthError(f"TikTok did not grant {', '.join(sorted(missing))}; nothing was stored")
    try:
        store(TOKEN_NAME, data["refresh_token"])
    except Exception as exc:  # keyring errors are not OSError; the token is never shown
        raise AuthError(
            f"the Windows Credential Manager refused the token ({type(exc).__name__}); "
            "nothing was stored: run this again"
        ) from None
    show(f"Stored {TOKEN_NAME} in the Windows Credential Manager. The token was not shown.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.tiktok_auth",
        description="Authorise TikTok uploads once; stores the refresh token in the Windows "
        "Credential Manager.",
    )
    parser.add_argument(
        "--direct", action="store_true", help="also ask for video.publish (mode: direct)"
    )
    args = parser.parse_args(argv)
    key = secret = ""
    try:
        config = load_config()
        if config.secrets.get(TOKEN_NAME):
            raise AuthError(
                f"{TOKEN_NAME} is set in .env: remove it there. TikTok replaces the token at "
                "each use, and .env would keep winning with a dead one"
            )
        key = read_credential(config, "TIKTOK_CLIENT_KEY")
        secret = read_credential(config, "TIKTOK_CLIENT_SECRET")
        authorize(key, secret, args.direct)
    except (AuthError, ConfigError, CredentialError, TikTokError, OSError) as exc:
        print(f"error: {redact(f'{type(exc).__name__}: {exc}', (key, secret))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
