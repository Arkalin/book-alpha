#!/usr/bin/env python3
"""Manage BookAlpha's dedicated local Codex OAuth session."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from contextlib import suppress
from time import monotonic
from typing import Any, TypeGuard
from urllib.parse import urlsplit

from bookalpha.utils.codex import (
    LOGIN_HINT,
    AppServer,
    CodexError,
    CodexTimeout,
    open_app_server,
)

_LOGIN_TIMEOUT = 300


def _show_auth_url(url: str) -> None:
    print(
        f"Open this OpenAI authorization link in your browser:\n{url}\n"
        "Return here after signing in. Press Ctrl+C to cancel.",
        flush=True,
    )


def _valid_auth_url(url: Any) -> TypeGuard[str]:
    if (
        not isinstance(url, str)
        or not url.isascii()
        or any(ord(c) <= 32 or ord(c) == 127 for c in url)
    ):
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return parsed.scheme == "https" and parsed.netloc == "auth.openai.com"


def _login(server: AppServer) -> None:
    pending: list[dict[str, Any]] = []
    login_id: str | None = None
    try:
        result = server.request(
            "account/login/start",
            {"type": "chatgpt"},
            monotonic() + 10,
            notifications=pending,
        )
        if result.get("type") != "chatgpt" or not isinstance(result.get("loginId"), str):
            raise CodexError("The Codex client returned an invalid ChatGPT login attempt.")
        login_id = result["loginId"]
        url = result.get("authUrl")
        if not login_id or not _valid_auth_url(url):
            raise CodexError("The Codex client returned an invalid authorization link.")
        _show_auth_url(url)
        deadline = monotonic() + _LOGIN_TIMEOUT
        while True:
            message = pending.pop(0) if pending else server.receive(deadline)
            params = message.get("params")
            if (
                message.get("method") == "account/login/completed"
                and isinstance(params, dict)
                and params.get("loginId") == login_id
            ):
                login_id = None
                if params.get("success") is not True:
                    raise CodexError("Codex login did not complete.")
                server.require_chatgpt(deadline)
                return
    finally:
        if login_id:
            with suppress(CodexError, KeyboardInterrupt):
                server.request("account/login/cancel", {"loginId": login_id}, monotonic() + 2)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("login", "status", "logout"))
    args = parser.parse_args(argv)
    try:
        deadline = monotonic() + 10
        with open_app_server(deadline) as server:
            if args.action == "login":
                _login(server)
                print("BookAlpha is signed in to Codex with ChatGPT.")
            elif args.action == "status":
                server.require_chatgpt(deadline)
                print("BookAlpha has a cached Codex ChatGPT session. Model access is not checked.")
            else:
                server.request("account/logout", {}, deadline)
                print("Signed out of BookAlpha's Codex profile.")
    except KeyboardInterrupt:
        print(f"Codex authorization cancelled. {LOGIN_HINT}", file=sys.stderr)
        return 130
    except CodexError as error:
        detail = f" {LOGIN_HINT}" if args.action == "login" and LOGIN_HINT not in str(error) else ""
        if isinstance(error, CodexTimeout) and args.action == "login":
            print(f"Codex authorization timed out.{detail}", file=sys.stderr)
        else:
            print(f"Error: {error}{detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
