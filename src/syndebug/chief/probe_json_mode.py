from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from m1_runtime_debugger.env import load_project_dotenv

load_project_dotenv()


def _make_client(api_base: str | None, api_key: str | None) -> OpenAI:
    resolved_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_key:
        raise RuntimeError("OPENAI_API_KEY is required")
    kwargs: Dict[str, Any] = {"api_key": resolved_key}
    resolved_base = api_base or os.getenv("OPENAI_BASE_URL")
    if resolved_base:
        kwargs["base_url"] = resolved_base
    return OpenAI(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe whether the current OpenAI-compatible endpoint/model supports response_format=json_object.")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL") or os.getenv("M1_MODEL") or "gpt-5.2-medium")
    parser.add_argument("--api-base", default=os.getenv("OPENAI_BASE_URL"))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--system-prompt",
        default="Output valid JSON only. Do not include markdown or any extra text.",
    )
    parser.add_argument(
        "--user-prompt",
        default='Return exactly this JSON object and nothing else: {"ok": true, "value": 1}',
    )
    args = parser.parse_args()

    client = _make_client(args.api_base, args.api_key)
    messages = [
        {"role": "system", "content": args.system_prompt},
        {"role": "user", "content": args.user_prompt},
    ]

    result: Dict[str, Any] = {
        "model": args.model,
        "api_base": args.api_base or "",
        "system_prompt": args.system_prompt,
        "user_prompt": args.user_prompt,
        "supports_response_format_json_object": False,
        "request_succeeded": False,
        "parsed_json": None,
        "raw_text": "",
        "error": "",
    }

    try:
        response = client.chat.completions.create(
            model=args.model,
            messages=messages,
            max_tokens=args.max_tokens,
            response_format={"type": "json_object"},
        )
        result["request_succeeded"] = True
        choice = (getattr(response, "choices", None) or [None])[0]
        message = getattr(choice, "message", None) if choice is not None else None
        content = getattr(message, "content", "") if message is not None else ""
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    text_parts.append(item["text"])
                elif isinstance(item, str):
                    text_parts.append(item)
            content = "\n".join(text_parts)
        text = str(content or "").strip()
        result["raw_text"] = text
        try:
            parsed = json.loads(text)
            result["parsed_json"] = parsed
            result["supports_response_format_json_object"] = isinstance(parsed, dict)
        except Exception as exc:
            result["error"] = f"json_parse_failed: {exc}"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
