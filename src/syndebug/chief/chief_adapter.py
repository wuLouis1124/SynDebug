from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CHIEF_RUNTIME_RUNNER = PROJECT_ROOT / "src" / "syndebug" / "chief" / "chief_runtime_runner.py"
CHIEF_DATASET_SUFFIX = 'GAIA_RUNTIME_HISTORY'

from syndebug.chief.path_config import ensure_project_sys_paths

ensure_project_sys_paths()

from m1_runtime_debugger.env import load_project_dotenv
from syndebug.chief.runtime_history_builder import build_runtime_semantic_log
from syndebug.chief.gaia_answer_eval import resolve_ground_truth_for_run

load_project_dotenv()


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(f'jsonl not found: {path}')
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _pick_single(base_dir: Path, pattern: str) -> Path:
    matches = sorted(base_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f'No file matched {pattern} under {base_dir}')
    return matches[0]


def derive_run_artifacts(run_dir: str | Path) -> Dict[str, Path]:
    run_dir = Path(run_dir).resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f'run_dir not found: {run_dir}')

    llm_dir = run_dir / 'record' / 'llm'
    artifacts = {
        'run_dir': run_dir,
        'llm_record': llm_dir / 'llm_record.jsonl',
        'llm_step_map': llm_dir / 'llm_step_map.jsonl',
        'history_pickle': _pick_single(run_dir, '*_history.pickle'),
        'cache_pickle': _pick_single(run_dir, '*_cache.pickle'),
        'history_json': _pick_single(run_dir, '*_history.json'),
        'logs_json': _pick_single(run_dir, '*_logs.json'),
    }
    missing = [str(path) for path in artifacts.values() if isinstance(path, Path) and not path.exists()]
    if missing:
        raise FileNotFoundError(f'Missing run artifacts: {missing}')
    return artifacts


def default_chief_output_dir(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir).resolve()
    return run_dir / 'chief'


def locate_result_jsonl(results_dir: str | Path) -> Path:
    results_dir = Path(results_dir)
    matches = sorted(results_dir.glob(f'results_CHIEF_*_{CHIEF_DATASET_SUFFIX}.jsonl'))
    if not matches:
        raise FileNotFoundError(f'No CHIEF result jsonl found under {results_dir}')
    return matches[0]


def _model_tag(model: str | None) -> str:
    return (model or os.getenv('CHIEF_MODEL') or os.getenv('OPENAI_MODEL') or 'model').replace('/', '-')


def _read_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except Exception:
        return default


def _truthy_env(name: str) -> bool:
    raw = os.getenv(name)
    return bool(raw and str(raw).strip().lower() in {'1', 'true', 'yes', 'on'})


def load_chief_result(result_jsonl: str | Path) -> Dict[str, Any]:
    rows = load_jsonl(result_jsonl)
    for row in rows:
        if isinstance(row, dict) and row.get('final_pred'):
            return row
    raise RuntimeError(f'No successful CHIEF result row found in {result_jsonl}')


def run_chief_analysis(
    history_json_path: str | Path,
    *,
    model: str | None = None,
    step6_model: str | None = None,
    results_dir: str | Path | None = None,
    out_tag: str | None = None,
    reuse_existing: bool = True,
) -> Dict[str, Any]:
    history_json_path = Path(history_json_path).resolve()
    if not history_json_path.exists():
        raise FileNotFoundError(f'history_json not found: {history_json_path}')
    if not CHIEF_RUNTIME_RUNNER.exists():
        raise FileNotFoundError(f'CHIEF runtime runner not found: {CHIEF_RUNTIME_RUNNER}')

    results_dir = Path(results_dir).resolve() if results_dir else default_chief_output_dir(history_json_path.parent)
    results_dir.mkdir(parents=True, exist_ok=True)

    out_tag = out_tag or history_json_path.parent.name
    sample_dir = results_dir / out_tag
    sample_dir.mkdir(parents=True, exist_ok=True)
    result_jsonl = sample_dir / f'results_CHIEF_{_model_tag(model)}_{CHIEF_DATASET_SUFFIX}.jsonl'
    runtime_history_input = sample_dir / '_inputs' / 'runtime_semantic_history.json'

    if reuse_existing:
        try:
            if result_jsonl.exists():
                return {
                    'results_dir': sample_dir,
                    'result_jsonl': result_jsonl,
                    'result': load_chief_result(result_jsonl),
                    'reused': True,
                    'runtime_history': runtime_history_input,
                }
        except Exception:
            pass

    build_runtime_semantic_log(
        history_json_path=history_json_path,
        output_path=runtime_history_input,
        ground_truth=resolve_ground_truth_for_run(out_tag, run_dir=history_json_path.parent),
    )

    cmd = [sys.executable, str(CHIEF_RUNTIME_RUNNER), '--runtime_history', str(runtime_history_input), '--results_root', str(results_dir), '--out_tag', out_tag]
    if model:
        cmd.extend(['--model', model])
    compaction_enabled = not _truthy_env('CHIEF_DISABLE_COMPACTION')
    if not compaction_enabled:
        cmd.append('--disable_compaction')

    env = os.environ.copy()
    env.setdefault('PYTHONIOENCODING', 'utf-8')
    env.setdefault('PYTHONUTF8', '1')
    if step6_model:
        env['CHIEF_STEP6_MODEL'] = str(step6_model).strip()
    stdout_path = sample_dir / 'chief_runtime_stdout.log'
    stderr_path = sample_dir / 'chief_runtime_stderr.log'
    invocation_path = sample_dir / 'chief_runtime_invocation.json'
    runner_timeout_sec = _read_float_env('CHIEF_RUNTIME_SUBPROCESS_TIMEOUT_SEC', 0.0)
    invocation_path.write_text(
        json.dumps(
            {
                'cmd': cmd,
                'cwd': str(PROJECT_ROOT),
                'runtime_history': str(runtime_history_input),
                'result_jsonl': str(result_jsonl),
                'stdout_log': str(stdout_path),
                'stderr_log': str(stderr_path),
                'timeout_sec': runner_timeout_sec if runner_timeout_sec > 0 else None,
                'compaction_enabled': compaction_enabled,
                'model': model or os.getenv('CHIEF_MODEL') or os.getenv('OPENAI_MODEL'),
                'step6_model': env.get('CHIEF_STEP6_MODEL'),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf-8',
    )

    try:
        with stdout_path.open('w', encoding='utf-8') as stdout_handle, stderr_path.open('w', encoding='utf-8') as stderr_handle:
            subprocess.run(
                cmd,
                check=True,
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=stdout_handle,
                stderr=stderr_handle,
                timeout=runner_timeout_sec if runner_timeout_sec > 0 else None,
            )
    except subprocess.TimeoutExpired as exc:
        with stderr_path.open('a', encoding='utf-8') as stderr_handle:
            stderr_handle.write(f'\n[chief_adapter] timeout after {runner_timeout_sec:.1f}s\n')
        raise RuntimeError(
            f'CHIEF runtime runner timed out after {runner_timeout_sec:.1f}s. '
            f'See {stderr_path}'
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f'CHIEF runtime runner failed. See {stdout_path} and {stderr_path}'
        ) from exc
    return {
        'results_dir': sample_dir,
        'result_jsonl': result_jsonl,
        'result': load_chief_result(result_jsonl),
        'reused': False,
        'runtime_history': runtime_history_input,
    }
