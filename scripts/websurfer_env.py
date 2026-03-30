#!/usr/bin/env python3
from __future__ import annotations

import os
from typing import Any, Dict
from urllib.parse import urlparse


def build_playwright_proxy_settings() -> Dict[str, Any] | None:
    raw = (
        os.environ.get("M1_WS_PROXY_SERVER")
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
    )
    if not raw:
        return None
    parsed = urlparse(raw)
    if not parsed.scheme or not parsed.hostname:
        return {"server": raw}
    server = f"{parsed.scheme}://{parsed.hostname}"
    if parsed.port:
        server += f":{parsed.port}"
    proxy: Dict[str, Any] = {"server": server}
    if parsed.username:
        proxy["username"] = parsed.username
    if parsed.password:
        proxy["password"] = parsed.password
    bypass = os.environ.get("M1_WS_PROXY_BYPASS") or os.environ.get("NO_PROXY") or os.environ.get("no_proxy")
    if bypass:
        proxy["bypass"] = bypass
    return proxy


def default_search_engine() -> str:
    return (os.environ.get("M1_WS_SEARCH_ENGINE") or "bing").strip().lower()


def ignore_https_errors() -> bool:
    return os.environ.get("M1_WS_IGNORE_HTTPS_ERRORS", "false").strip().lower() == "true"
