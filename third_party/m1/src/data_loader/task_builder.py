from pathlib import Path
from typing import Optional, Tuple

from .gaia_dataset import pick_field


def _resolve_attachment_paths(
    *,
    file_path: str,
    gaia_root: Path,
    split_root: Path,
) -> Tuple[Path, Optional[Path]]:
    """
    返回:
      - host_abs: 宿主机绝对路径（尽量指向真实存在文件；不存在也给一个合理 guess）
      - rel_to_gaia: 若该文件在 gaia_root 下，返回相对路径；否则 None
    """
    p = Path(file_path)

    # 可能是绝对路径（Windows/WSL/Unix），也可能是相对路径
    candidates = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(gaia_root / p)
        candidates.append(split_root / p)

    host_abs = None
    for c in candidates:
        try:
            if c.exists():
                host_abs = c.resolve()
                break
        except Exception:
            pass

    # 如果都不存在，给个“最可能”的（不崩即可，方便你 debug）
    if host_abs is None:
        host_abs = (gaia_root / p).resolve() if not p.is_absolute() else p

    # 计算是否能映射进容器（必须在 gaia_root 内）
    rel_to_gaia = None
    try:
        rel_to_gaia = host_abs.relative_to(gaia_root.resolve())
    except Exception:
        rel_to_gaia = None

    return host_abs, rel_to_gaia


def build_task(
    ex: dict,
    *,
    index: int,
    gaia_root: Path,
    split_root: Path,
) -> str:
    task_id = pick_field(ex, "task_id", default=f"idx_{index}")
    question = pick_field(ex, "Question", "question", default="")
    level = pick_field(ex, "Level", "level", default="unknown")

    file_path = pick_field(ex, "file_path", default=None)
    file_name = pick_field(ex, "file_name", default=None)

    host_attachment_abs = None
    docker_attachment_abs = None

    if file_path:
        host_attachment_abs, rel_to_gaia = _resolve_attachment_paths(
            file_path=str(file_path),
            gaia_root=gaia_root,
            split_root=split_root,
        )
        if rel_to_gaia is not None:
            docker_attachment_abs = f"/mnt/gaia/{rel_to_gaia.as_posix()}"

    parts = []
    parts.append(f"You are solving a GAIA task. TaskID={task_id}, Level={level}.")
    parts.append("Rule: Prefer reading local attachments. Do NOT browse the internet unless absolutely necessary.")
    parts.append("Rule: If you decide to execute code, keep it minimal and explain why first.")
    parts.append("Rule: If you run code in the executor, you can access mounted paths:")
    parts.append("  - GAIA is mounted read-only at /mnt/gaia")
    parts.append("  - Output directory is mounted read-write at /mnt/out")

    if host_attachment_abs:
        parts.append(f"\nHost attachment path (for FileSurfer): {str(host_attachment_abs)}")
        if docker_attachment_abs:
            parts.append(f"Docker attachment path (for code execution): {docker_attachment_abs}")
        if file_name:
            parts.append(f"Attachment name: {file_name}")
        parts.append("Use FileSurfer to read the host attachment if needed. Use the docker path if you write code.")

    parts.append("\nQuestion:\n" + str(question))
    parts.append("\nReturn only the final answer at the end.")
    return "\n".join(parts)
