from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_project_env(*, override: bool = True) -> str | None:
    env_path = get_project_root() / ".env"
    if not env_path.exists():
        return None
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError:
        return str(env_path)
    load_dotenv(dotenv_path=env_path, override=override)
    return str(env_path)
