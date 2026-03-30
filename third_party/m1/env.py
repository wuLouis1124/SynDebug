import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


try:
    BASE_DIR = Path(__file__).absolute().parent  # project root (main.py directory)
except Exception:
    BASE_DIR = Path.cwd()  # 项目根目录（main.py 所在目录）


def _parse_bool(s: str) -> bool:
    return s.strip().lower() in {"1", "true", "yes", "y", "on"}


def _get_env(name: str, default, cast: Callable):
    val = os.environ.get(name, None)
    if val is None or val == "":
        return default
    try:
        return cast(val)
    except Exception:
        return default


def _load_dotenv_like(dotenv_path: Path) -> None:
    """
    极简 .env 读取：KEY=VALUE，支持 # 注释。
    不覆盖已存在的环境变量。
    """
    if not dotenv_path.exists():
        return
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


# 尝试加载项目根目录下的 .env（如果你创建了）
_load_dotenv_like(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    # 数据相关
    gaia_root: str = "GAIA"         # 相对/绝对均可；相对路径以 BASE_DIR 为根
    year: str = "2023"
    split_name: str = "test"        # "test" 或 "validation"
    index: int = 0
    level: int = 3

    # OpenAI-compatible 服务
    model_name: str = "gpt-5.1"
    base_url: str = ""
    api_key: str = ""

    # Docker executor
    docker_image: str = "python:3.12-slim"

    # 运行输出
    runs_subdir: str = "runs/m1_gaia_one"

    # 客户端参数
    timeout_s: int = 120
    max_retries: int = 3


def load_settings_from_env() -> Settings:
    """
    从环境变量覆盖默认设置（没设置就用默认）。
    """
    defaults = Settings()

    return Settings(
        gaia_root=_get_env("GAIA_ROOT", defaults.gaia_root, str),
        year=_get_env("GAIA_YEAR", defaults.year, str),
        split_name=_get_env("GAIA_SPLIT", defaults.split_name, str),
        index=_get_env("GAIA_INDEX", defaults.index, int),
        level=_get_env("GAIA_LEVEL", defaults.level, int),

        model_name=_get_env("OPENAI_MODEL", defaults.model_name, str),
        base_url=_get_env("OPENAI_BASE_URL", defaults.base_url, str),
        api_key=_get_env("OPENAI_API_KEY", defaults.api_key, str),

        docker_image=_get_env("DOCKER_IMAGE", defaults.docker_image, str),
        runs_subdir=_get_env("RUNS_SUBDIR", defaults.runs_subdir, str),

        timeout_s=_get_env("OPENAI_TIMEOUT", defaults.timeout_s, int),
        max_retries=_get_env("OPENAI_MAX_RETRIES", defaults.max_retries, int),
    )
