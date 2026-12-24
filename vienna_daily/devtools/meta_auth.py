"""One-time set-up of the Facebook and Instagram publishers: the Page token and the two ids.

    python -m vienna_daily.devtools.meta_auth [--page PAGE_ID]

Run by the lead. Needs META_APP_ID and META_APP_SECRET (a Meta app of type Business) in .env
or the Windows Credential Manager. It asks for a short-lived USER token made in Meta's own
Graph API Explorer (developers.facebook.com/tools/explorer) with the permissions
pages_show_list, pages_read_engagement, pages_manage_posts, instagram_basic and
instagram_content_publish. The token is typed hidden and never printed, logged or stored.

Official flow: the user token is exchanged for a long-lived one, which gives the Page's own
long-lived token (Meta: no expiry date, but it can be revoked). Stored in the Windows
Credential Manager: META_PAGE_TOKEN, FACEBOOK_PAGE_ID and, when a professional Instagram
account is linked to the Page, INSTAGRAM_USER_ID.
"""

from __future__ import annotations

import argparse
import getpass
import sys
import urllib.parse
from collections.abc import Callable
from typing import Any

from vienna_daily.core.config import ConfigError, load_config
from vienna_daily.core.credentials import (
    CredentialError,
    read_credential,
    redact,
    store_credential,
)
from vienna_daily.plugins.publisher.meta import (
    Graph,
    MetaError,
    MetaSettings,
    answer,
    api_error,
    text_id,
)
from vienna_daily.plugins.publisher.youtube import Transport, urllib_transport


class MetaAuthError(Exception):
    """The set-up did not finish (the message holds no secret)."""


def long_lived(app_id: str, secret: str, user_token: str, send: Transport) -> str:
    settings = MetaSettings()
    query = urllib.parse.urlencode(  # Meta documents this exchange as a GET with these names
        {
            "grant_type": "fb_exchange_token",
            "client_id": app_id,
            "client_secret": secret,
            "fb_exchange_token": user_token,
        }
    )
    url = f"https://graph.facebook.com/{settings.api_version}/oauth/access_token?{query}"
    what = "exchanging the user token"
    response = send("GET", url, {}, None, 60.0)
    if response.status != 200:
        raise api_error(response, what, (user_token, secret))
    return text_id(answer(response, what), "access_token", what)


def choose_page(pages: list[dict[str, Any]], wanted: str | None) -> str:
    """The id of the Page to use: `wanted`, or the only one there is."""
    if wanted:
        return wanted
    if len(pages) == 1:
        return str(pages[0].get("id", ""))
    if not pages:
        raise MetaAuthError("this user token sees no Facebook Page (permission pages_show_list?)")
    listed = "; ".join(f"{p.get('id')} = {p.get('name')}" for p in pages)
    raise MetaAuthError(f"several Pages: repeat with --page ID ({listed})")


def set_up(
    app_id: str,
    secret: str,
    user_token: str,
    page: str | None = None,
    send: Transport = urllib_transport,
    store: Callable[[str, str], None] = store_credential,
    show: Callable[[str], None] = print,
) -> None:
    graph = Graph(MetaSettings(max_retries=1), long_lived(app_id, secret, user_token, send), send)
    if not page:
        data = graph.get("me/accounts", "id,name", "listing the Pages").get("data")
        page = choose_page(data if isinstance(data, list) else [], None)
    what = "reading the Page"
    found = graph.get(page, "id,name,access_token,instagram_business_account", what)
    token = text_id(found, "access_token", what)
    values = {"META_PAGE_TOKEN": token, "FACEBOOK_PAGE_ID": text_id(found, "id", what)}
    linked = found.get("instagram_business_account")
    if isinstance(linked, dict):
        values["INSTAGRAM_USER_ID"] = text_id(linked, "id", "reading the Instagram account")
    for name, value in values.items():
        try:
            store(name, value)
        except Exception as exc:  # keyring errors are not OSError; the value is never shown
            raise MetaAuthError(
                f"the Windows Credential Manager refused {name} ({type(exc).__name__}): "
                "run this again"
            ) from None
    show(f"Page: {found.get('name', '?')}. Stored: {', '.join(values)} (values not shown).")
    if "INSTAGRAM_USER_ID" not in values:
        show(
            "No Instagram account is linked to this Page: link a professional (business or "
            "creator) account in the Page's settings, then run this again."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.meta_auth",
        description="Set up Facebook and Instagram uploads once; stores the Page token in the "
        "Windows Credential Manager.",
    )
    parser.add_argument("--page", help="the Facebook Page id, when there are several")
    args = parser.parse_args(argv)
    app_id = secret = user_token = ""
    try:
        config = load_config()
        app_id = read_credential(config, "META_APP_ID")
        secret = read_credential(config, "META_APP_SECRET")
        user_token = getpass.getpass("User token from the Graph API Explorer (hidden): ").strip()
        if not user_token:
            raise MetaAuthError("no token was given; nothing was changed")
        set_up(app_id, secret, user_token, args.page)
    except (MetaAuthError, MetaError, ConfigError, CredentialError, OSError, EOFError) as exc:
        message = redact(f"{type(exc).__name__}: {exc}", (secret, user_token))
        print(f"error: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
