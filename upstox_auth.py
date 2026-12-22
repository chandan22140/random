"""
Upstox authentication helper for SMC_analyser.

Note on Upstox token lifecycle (per Upstox API docs):
- Upstox does NOT issue OAuth refresh tokens (grant_type=refresh_token is unsupported).
- Standard OAuth access tokens expire daily at 3:30 AM IST (not hourly).
- For backtesting / read-only historical data, Upstox provides a long-lived
  "Analytics Token" (valid for 1 year) in https://account.upstox.com/developer/apps
  under the Analytics tab. Put it in .env as UPSTOX_ACCESS_TOKEN=... to avoid
  daily logins altogether.

If you need a standard daily OAuth token, run this script:
    python upstox_auth.py
It starts a local HTTP listener on your redirect URI, opens the Upstox login
page, captures the authorization code automatically, exchanges it for an
access_token, and saves UPSTOX_ACCESS_TOKEN to .env.
"""

from __future__ import annotations

import os
import sys
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Optional

import requests

ENV_PATH = Path(__file__).resolve().parent / ".env"
AUTH_DIALOG_URL = "https://api.upstox.com/v2/login/authorization/dialog"
TOKEN_URL = "https://api.upstox.com/v2/login/authorization/token"
TEST_CANDLE_URL = "https://api.upstox.com/v2/historical-candle/NSE_INDEX|Nifty%2050/day/2026-01-10/2026-01-01"
DEFAULT_TG_BOT_TOKEN = "6578694344:AAGKwvfmwOK5FTG5ue3PJHVbHf3LWLsMtuY"
DEFAULT_TG_CHAT_ID = "800851598"


def send_telegram_message(text: str) -> None:
    """Send a notification to Telegram (fails softly if offline/misconfigured)."""
    bot_token = os.environ.get("TG_BOT_TOKEN", DEFAULT_TG_BOT_TOKEN)
    chat_id = os.environ.get("TG_CHAT_ID", DEFAULT_TG_CHAT_ID)
    if not bot_token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=15,
        ).raise_for_status()
    except Exception as exc:
        print(f"Telegram send_message failed: {exc}", flush=True)


def load_env(path: Path = ENV_PATH) -> dict[str, str]:
    """Read key=value pairs from .env into os.environ and return them."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        values[key] = val
        os.environ.setdefault(key, val)
    return values


def save_env_key(key: str, value: str, path: Path = ENV_PATH) -> None:
    """Insert or update a key=value line in .env."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    updated = False
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            existing_key = stripped.split("=", 1)[0].strip()
            if existing_key == key:
                new_lines.append(f"{key}={value}")
                updated = True
                continue
        new_lines.append(line)
    if not updated:
        new_lines.append(f"{key}={value}")
    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def get_credentials() -> tuple[str, str, str]:
    """Return (api_key, api_secret, redirect_uri) from environment."""
    load_env()
    api_key = os.environ.get("UPSTOX_API_KEY") or os.environ.get("API_Key", "")
    api_secret = os.environ.get("UPSTOX_API_SECRET") or os.environ.get("API_Secret", "")
    redirect_uri = os.environ.get("UPSTOX_REDIRECT_URI", "http://127.0.0.1:8000/")
    if not api_key or not api_secret:
        raise RuntimeError(
            "Missing API key/secret in .env. Set UPSTOX_API_KEY and UPSTOX_API_SECRET "
            "(or API_Key and API_Secret)."
        )
    return api_key, api_secret, redirect_uri


def verify_token(access_token: str) -> bool:
    """Return True if the token works against Upstox's historical candle endpoint."""
    if not access_token:
        return False
    resp = requests.get(
        TEST_CANDLE_URL,
        headers={"Accept": "application/json", "Authorization": f"Bearer {access_token}"},
        timeout=30,
    )
    return resp.status_code == 200


def capture_auth_code(api_key: str, redirect_uri: str) -> str:
    """Open the Upstox login URL and capture the single-use ?code= callback."""
    parsed = urllib.parse.urlparse(redirect_uri)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    captured: dict[str, Optional[str]] = {"code": None, "error": None}

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if "code" in query:
                captured["code"] = query["code"][0]
                body = b"<h2>Upstox authorization successful. You can close this tab.</h2>"
                self.send_response(200)
            else:
                captured["error"] = query.get("error", ["Missing authorization code"])[0]
                body = f"<h2>Authorization failed: {captured['error']}</h2>".encode()
                self.send_response(400)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # Silence default HTTP server logs.

    params = urllib.parse.urlencode(
        {"response_type": "code", "client_id": api_key, "redirect_uri": redirect_uri}
    )
    login_url = f"{AUTH_DIALOG_URL}?{params}"

    server = HTTPServer((host, port), CallbackHandler)
    print(
        f"Opening Upstox login in your browser...\nIf it does not open, visit:\n{login_url}",
        flush=True,
    )
    send_telegram_message(f"Upstox login required:\n{login_url}")
    webbrowser.open(login_url)

    while captured["code"] is None and captured["error"] is None:
        server.handle_request()
    server.server_close()

    if captured["error"] or not captured["code"]:
        raise RuntimeError(f"OAuth callback error: {captured['error']}")
    return captured["code"]


def exchange_code_for_token(
    code: str, api_key: str, api_secret: str, redirect_uri: str
) -> str:
    """Exchange a single-use OAuth authorization code for an access_token."""
    resp = requests.post(
        TOKEN_URL,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        data={
            "code": code,
            "client_id": api_key,
            "client_secret": api_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=30,
    )
    resp.raise_for_status()
    token = resp.json().get("access_token")
    if not token:
        raise RuntimeError(f"No access_token in response: {resp.text}")
    return token


def main() -> int:
    load_env()
    existing = os.environ.get("UPSTOX_ACCESS_TOKEN", "")
    if "--force" not in sys.argv and existing:
        if verify_token(existing):
            print("Current UPSTOX_ACCESS_TOKEN is valid.")
            return 0
        print("Existing UPSTOX_ACCESS_TOKEN is expired or invalid; starting OAuth login...")

    api_key, api_secret, redirect_uri = get_credentials()
    code = capture_auth_code(api_key, redirect_uri)
    token = exchange_code_for_token(code, api_key, api_secret, redirect_uri)
    save_env_key("UPSTOX_ACCESS_TOKEN", token)
    print("Saved fresh UPSTOX_ACCESS_TOKEN to .env (valid until 3:30 AM IST).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
