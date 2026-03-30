#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="$ASE_ROOT/src:$ASE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
LOG_ROOT="${M1_GAIA_LOG_ROOT:-$ASE_ROOT/logs/gaia}"
ENV_FILE="$ASE_ROOT/.env"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source <(python - "$ENV_FILE" <<'PY'
from pathlib import Path
import sys

text = Path(sys.argv[1]).read_text(encoding="utf-8-sig")
sys.stdout.write(text.replace("\r\n", "\n").replace("\r", "\n"))
PY
)
  set +a
fi

YEAR="${YEAR:-${GAIA_YEAR:-2023}}"
SPLIT="${SPLIT:-${GAIA_SPLIT:-validation}}"
LEVELS="${LEVELS:-1 2 3}"
GAIA_ROOT_DIR="${GAIA_ROOT:-$ASE_ROOT/datasets/gaia}"
RECORD_PORT="${RECORD_PORT:-8081}"
DYNAMIC_PORT="${DYNAMIC_PORT:-8082}"
M1_MODEL_CLI="${M1_MODEL_CLI:-${M1_MODEL:-${OPENAI_MODEL:-gpt-5.2-medium}}}"
CHIEF_MODEL_CLI="${CHIEF_MODEL_CLI:-${CHIEF_MODEL:-gpt-5.2-medium}}"
MAX_ROUNDS="${MAX_ROUNDS:-5}"
LAMBDA_WEIGHT="${LAMBDA_WEIGHT:-0.5}"
FRESH_RUN="${FRESH_RUN:-0}"
RESUME="${RESUME:-1}"
CONTINUE_DYNAMIC="${CONTINUE_DYNAMIC:-0}"
START_INDEX="${START_INDEX:-}"
END_INDEX="${END_INDEX:-}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SUMMARY_PATH="$LOG_ROOT/batch_dynamic_summary_${YEAR}_${SPLIT}_${TIMESTAMP}.jsonl"
mkdir -p "$LOG_ROOT"

normalize_path_for_wsl() {
  local raw="$1"
  if command -v wslpath >/dev/null 2>&1; then
    wslpath -a "$raw" 2>/dev/null && return 0
  fi
  python - "$raw" <<'PY'
import os
import re
import sys

raw = sys.argv[1]
m = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
if m and os.name != "nt":
    drive = m.group(1).lower()
    suffix = m.group(2).replace("\\", "/")
    print(f"/mnt/{drive}/{suffix}")
else:
    print(raw)
PY
}

GAIA_ROOT_DIR="$(normalize_path_for_wsl "$GAIA_ROOT_DIR")"

if [[ -n "$START_INDEX" && ! "$START_INDEX" =~ ^[0-9]+$ ]]; then
  echo "[batch] invalid START_INDEX=$START_INDEX (expected non-negative integer)"
  exit 2
fi
if [[ -n "$END_INDEX" && ! "$END_INDEX" =~ ^[0-9]+$ ]]; then
  echo "[batch] invalid END_INDEX=$END_INDEX (expected non-negative integer)"
  exit 2
fi
if [[ -n "$START_INDEX" && -n "$END_INDEX" ]] && (( START_INDEX > END_INDEX )); then
  echo "[batch] invalid range START_INDEX=$START_INDEX END_INDEX=$END_INDEX"
  exit 2
fi

count_for_level() {
  local level="$1"
  python - "$GAIA_ROOT_DIR" "$YEAR" "$SPLIT" "$level" <<'PY'
from pathlib import Path
import sys
import pyarrow.parquet as pq

gaia_root = Path(sys.argv[1])
year = sys.argv[2]
split_name = sys.argv[3]
level = int(sys.argv[4])
parquet_path = gaia_root / year / split_name / f"metadata.level{level}.parquet"
pf = pq.ParquetFile(parquet_path)
print(pf.metadata.num_rows)
PY
}

index_selected() {
  local idx="$1"
  if [[ -n "$START_INDEX" ]] && (( idx < START_INDEX )); then
    return 1
  fi
  if [[ -n "$END_INDEX" ]] && (( idx > END_INDEX )); then
    return 1
  fi
  return 0
}

selected_count_for_level() {
  local level_count="$1"
  local start_idx=0
  local end_idx=$((level_count - 1))

  if (( level_count <= 0 )); then
    echo 0
    return
  fi

  if [[ -n "$START_INDEX" ]]; then
    start_idx="$START_INDEX"
  fi
  if [[ -n "$END_INDEX" ]]; then
    end_idx="$END_INDEX"
  fi

  if (( start_idx >= level_count )); then
    echo 0
    return
  fi
  if (( end_idx >= level_count )); then
    end_idx=$((level_count - 1))
  fi
  if (( start_idx > end_idx )); then
    echo 0
    return
  fi

  echo $((end_idx - start_idx + 1))
}

append_summary() {
  local payload="$1"
  printf '%s\n' "$payload" >> "$SUMMARY_PATH"
}

record_ready() {
  local run_dir="$1"
  [[ -f "$run_dir/record/llm/llm_record.jsonl" ]] || return 1
  compgen -G "$run_dir/*_history.json" > /dev/null || return 1
  compgen -G "$run_dir/*_logs.json" > /dev/null || return 1
  return 0
}

dynamic_summary_file() {
  local run_dir="$1"
  echo "$run_dir/chief_dynamic_replay/dynamic_rerank_summary.json"
}

dynamic_completed() {
  local run_dir="$1"
  [[ -f "$(dynamic_summary_file "$run_dir")" ]]
}

emit_existing_summary() {
  local run_label="$1"
  local level="$2"
  local idx="$3"
  local run_dir="$4"
  python - "$run_label" "$level" "$idx" "$(dynamic_summary_file "$run_dir")" <<'PY'
import json, sys
run_label, level, index, summary_path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
data = json.load(open(summary_path, encoding="utf-8"))
repair_success = data.get("repair_success")
if repair_success is None:
    repair_success = bool(data.get("solved"))
print(json.dumps({
    "run_label": run_label,
    "level": level,
    "index": index,
    "record_status": "reused",
    "chief_dynamic_status": "reused",
    "solved": bool(repair_success),
    "repair_success": bool(repair_success),
    "replay_completed_any": bool(data.get("replay_completed_any")),
    "stop_reason": data.get("stop_reason", ""),
    "rounds_executed": data.get("rounds_executed"),
    "skipped_completed": True,
}, ensure_ascii=False))
PY
}

record_task_success() {
  local run_label="$1"
  local run_dir="$2"
  python - "$run_label" "$run_dir" "$ASE_ROOT" <<'PY'
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[3])
from syndebug.chief.gaia_answer_eval import evaluate_history_answer

run_label = sys.argv[1]
run_dir = Path(sys.argv[2]).resolve()
history_matches = sorted(run_dir.glob("*_history.json"))
if not history_matches:
    print("false")
    raise SystemExit(0)
result = evaluate_history_answer(
    history_json_path=history_matches[0],
    run_label=run_label,
    run_dir=run_dir,
    judge_model=os.getenv("CHIEF_ANSWER_JUDGE_MODEL") or os.getenv("CHIEF_DYNAMIC_RERANK_MODEL") or os.getenv("CHIEF_STEP6_MODEL") or os.getenv("CHIEF_MODEL") or os.getenv("OPENAI_MODEL"),
    enable_llm_judge=os.getenv("CHIEF_ENABLE_LLM_JUDGE", "true").strip().lower() in {"1", "true", "yes", "on"},
)
print("true" if result.get("answer_correct") else "false")
PY
}

TOTAL_SAMPLES=0
for level in $LEVELS; do
  count="$(count_for_level "$level")"
  selected_count="$(selected_count_for_level "$count")"
  TOTAL_SAMPLES=$((TOTAL_SAMPLES + selected_count))
done

range_desc="[all]"
if [[ -n "$START_INDEX" || -n "$END_INDEX" ]]; then
  range_desc="[${START_INDEX:-0}:${END_INDEX:-end}]"
fi

echo "[batch] start year=$YEAR split=$SPLIT levels=[$LEVELS] index_range=$range_desc total_samples=$TOTAL_SAMPLES"
echo "[batch] summary -> $SUMMARY_PATH"

sample_index=0
for level in $LEVELS; do
  level_count="$(count_for_level "$level")"
  selected_count="$(selected_count_for_level "$level_count")"
  echo "[batch] level=$level count=$level_count selected=$selected_count"

  for ((idx=0; idx<level_count; idx++)); do
    if ! index_selected "$idx"; then
      continue
    fi
    sample_index=$((sample_index + 1))
    run_label="gaia_l${level}_i${idx}"
    run_dir="$LOG_ROOT/$run_label"

    echo
    echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label] start"

    if [[ "$FRESH_RUN" == "1" ]]; then
      rm -rf "$run_dir" "$LOG_ROOT/restored_session"
    elif [[ "$RESUME" != "1" ]]; then
      rm -rf "$run_dir/chief" "$run_dir/chief_replay" "$run_dir/chief_dynamic_replay" "$LOG_ROOT/restored_session"
    fi

    record_status="ok"
    chief_status="skipped"
    chief_stop_reason=""
    chief_rounds=""
    solved=""
    replay_completed_any="false"

    if [[ "$FRESH_RUN" != "1" && "$RESUME" == "1" && "$CONTINUE_DYNAMIC" != "1" ]] && dynamic_completed "$run_dir"; then
      echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label] skip completed sample"
      append_summary "$(emit_existing_summary "$run_label" "$level" "$idx" "$run_dir")"
      continue
    fi

    if [[ "$FRESH_RUN" != "1" && "$RESUME" == "1" ]] && record_ready "$run_dir"; then
      record_status="reused"
      echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label][record] reuse existing artifacts"
    else
      echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label][record] launch"
      if ! python "$ASE_ROOT/scripts/m1_record_runner.py" \
        --dataset GAIA \
        --index "$idx" \
        --level "$level" \
        --year "$YEAR" \
        --split "$SPLIT" \
        --gaia-root "$GAIA_ROOT_DIR" \
        --port "$RECORD_PORT" \
        --model "$M1_MODEL_CLI" \
        --auto-exit; then
        if record_ready "$run_dir"; then
          record_status="ok_with_artifacts"
          echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label][record] nonzero exit, but artifacts are complete; continue"
        else
          record_status="error"
          echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label][record] failed"
          append_summary "$(python - "$run_label" "$level" "$idx" "$record_status" <<'PY'
import json, sys
print(json.dumps({
    "run_label": sys.argv[1],
    "level": int(sys.argv[2]),
    "index": int(sys.argv[3]),
    "record_status": sys.argv[4],
    "chief_dynamic_status": "not_run",
}, ensure_ascii=False))
PY
)"
          continue
        fi
      fi
      echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label][record] done status=$record_status"
    fi

    if [[ "$(record_task_success "$run_label" "$run_dir")" == "true" ]]; then
      echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label] baseline already correct; skip dynamic"
      append_summary "$(python - "$run_label" "$level" "$idx" "$record_status" <<'PY'
import json, sys
print(json.dumps({
    "run_label": sys.argv[1],
    "level": int(sys.argv[2]),
    "index": int(sys.argv[3]),
    "record_status": sys.argv[4],
    "chief_dynamic_status": "baseline_already_correct",
    "solved": True,
    "repair_success": True,
    "replay_completed_any": False,
    "stop_reason": "baseline_already_correct",
    "rounds_executed": 0,
}, ensure_ascii=False))
PY
)"
      continue
    fi

    if [[ "$FRESH_RUN" != "1" && "$RESUME" == "1" && "$CONTINUE_DYNAMIC" != "1" ]]; then
      rm -rf "$run_dir/chief" "$run_dir/chief_replay" "$run_dir/chief_dynamic_replay" "$LOG_ROOT/restored_session"
    fi

    echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label][chief+dynamic] launch"
if python -m syndebug.chief.chief_dynamic_replay_runner \
      --run-dir "$run_dir" \
      --port "$DYNAMIC_PORT" \
      --chief-model "$CHIEF_MODEL_CLI" \
      --model "$M1_MODEL_CLI" \
      --max-rounds "$MAX_ROUNDS" \
      --lambda-weight "$LAMBDA_WEIGHT" \
      --reuse-chief-output; then
      chief_status="ok"
    else
      chief_status="error"
    fi

    summary_file="$run_dir/chief_dynamic_replay/dynamic_rerank_summary.json"
    if [[ -f "$summary_file" ]]; then
      readarray -t summary_fields < <(python - "$summary_file" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
repair_success = data.get("repair_success")
if repair_success is None:
    repair_success = bool(data.get("solved"))
print("true" if repair_success else "false")
print("true" if data.get("replay_completed_any") else "false")
print(str(data.get("stop_reason", "")))
print(str(data.get("rounds_executed", "")))
PY
)
      solved="${summary_fields[0]:-false}"
      replay_completed_any="${summary_fields[1]:-false}"
      chief_stop_reason="${summary_fields[2]:-}"
      chief_rounds="${summary_fields[3]:-}"
    fi

    if [[ "$chief_status" == "ok" ]]; then
      echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label][chief+dynamic] done repair_success=$solved replay_completed_any=${replay_completed_any:-false} stop_reason=${chief_stop_reason:-unknown} rounds=${chief_rounds:-unknown}"
    else
      echo "[batch][$sample_index/$TOTAL_SAMPLES][$run_label][chief+dynamic] failed"
    fi

    append_summary "$(python - "$run_label" "$level" "$idx" "$record_status" "$chief_status" "$solved" "${replay_completed_any:-false}" "$chief_stop_reason" "$chief_rounds" <<'PY'
import json, sys
print(json.dumps({
    "run_label": sys.argv[1],
    "level": int(sys.argv[2]),
    "index": int(sys.argv[3]),
    "record_status": sys.argv[4],
    "chief_dynamic_status": sys.argv[5],
    "solved": sys.argv[6] == "true",
    "repair_success": sys.argv[6] == "true",
    "replay_completed_any": sys.argv[7] == "true",
    "stop_reason": sys.argv[8],
    "rounds_executed": int(sys.argv[9]) if sys.argv[9] else None,
}, ensure_ascii=False))
PY
)"
  done
done

echo
echo "[batch] finished summary=$SUMMARY_PATH"
