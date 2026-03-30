from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _load_env_settings() -> tuple[str, str, str]:
    """
    Load base_url, api_key, default_model from env.py if available.
    """
    try:
        repo_root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_root / "src"))
        from sweagent_replay_lab.env import load_env_settings  # type: ignore

        settings = load_env_settings()
        return settings.base_url, settings.api_key, settings.default_model
    except Exception:
        return "", "", ""


def _request_json(url: str, method: str, headers: dict[str, str], payload: dict | None, timeout: int):
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        try:
            return resp.status, json.loads(body.decode("utf-8"))
        except Exception:
            return resp.status, body.decode("utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check OpenAI-compatible model endpoint connectivity."
    )
    parser.add_argument("--base_url", default="", help="Base URL (e.g. https://api.example.com/v1)")
    parser.add_argument("--api_key", default="", help="API key")
    parser.add_argument("--model", default="", help="Model name for chat test")
    parser.add_argument("--max_tokens", type=int, default=16, help="max_tokens for chat test")
    parser.add_argument("--temperature", type=float, default=0.0, help="temperature for chat test")
    parser.add_argument("--timeout", type=int, default=15, help="Timeout in seconds")
    parser.add_argument("--skip_chat", action="store_true", help="Skip chat completion test")
    args = parser.parse_args()

    base_url_env, api_key_env, default_model = _load_env_settings()
    base_url = (args.base_url or base_url_env or "").strip()
    api_key = (args.api_key or api_key_env or "").strip()
    model = (args.model or default_model or "").strip()

    if not base_url:
        print("ERROR: base_url is empty. Provide --base_url or set in env.py.", file=sys.stderr)
        return 2
    if not base_url.endswith("/v1"):
        base_url = base_url.rstrip("/") + "/v1"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    print(f"Base URL: {base_url}")
    print(f"API key present: {bool(api_key)}")
    print(f"Model: {model or '(none)'}")

    # 1) Models endpoint
    try:
        t0 = time.time()
        status, body = _request_json(
            f"{base_url}/models", "GET", headers, payload=None, timeout=args.timeout
        )
        dt = time.time() - t0
        print(f"[models] status={status} time={dt:.2f}s")
        print(str(body)[:500])
    except urllib.error.HTTPError as exc:
        print(f"[models] HTTPError {exc.code}: {exc.reason}", file=sys.stderr)
        try:
            print(exc.read().decode("utf-8", errors="replace")[:500])
        except Exception:
            pass
    except Exception as exc:
        print(f"[models] error: {exc}", file=sys.stderr)

    if args.skip_chat:
        return 0

    if not model:
        print("Skipping chat test (no model specified).", file=sys.stderr)
        return 0

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    try:
        t0 = time.time()
        status, body = _request_json(
            f"{base_url}/chat/completions",
            "POST",
            headers,
            payload=payload,
            timeout=args.timeout,
        )
        dt = time.time() - t0
        print(f"[chat] status={status} time={dt:.2f}s")
        print(str(body)[:500])
    except urllib.error.HTTPError as exc:
        print(f"[chat] HTTPError {exc.code}: {exc.reason}", file=sys.stderr)
        try:
            print(exc.read().decode("utf-8", errors="replace")[:500])
        except Exception:
            pass
    except Exception as exc:
        print(f"[chat] error: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
