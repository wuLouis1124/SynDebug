#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="$ASE_ROOT/src:$ASE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
ENV_FILE="$ASE_ROOT/.env"
CHIEF_SWE_ROOT="$ASE_ROOT"

declare -A CLI_ENV_OVERRIDES=()
for key in \
  OPENAI_BASE_URL OPENAI_MODEL OPENAI_API_KEY \
  SWE_BASE_URL SWE_API_KEY SWE_MODEL \
  CHIEF_BASE_URL CHIEF_API_KEY CHIEF_MODEL CHIEF_STEP6_MODEL CHIEF_DYNAMIC_RERANK_MODEL \
  SWEAGENT_SWEBENCH_SUBSET SWEAGENT_SWEBENCH_SPLIT \
  SWE_INSTANCES_PATH SWEAGENT_INSTANCES_PATH \
  SWE_LOG_ROOT CHIEF_SWE_RUNS_ROOT \
  PIPELINE_MODE PLAN_INDEX MAX_INSTANCES MAX_ROUNDS LAMBDA_WEIGHT \
  FRESH_RUN RESUME START_INDEX END_INDEX INSTANCE_IDS SWEAGENT_ARGS; do
  if [[ -v "$key" ]]; then
    CLI_ENV_OVERRIDES["$key"]="${!key}"
  fi
done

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

for key in "${!CLI_ENV_OVERRIDES[@]}"; do
  export "$key=${CLI_ENV_OVERRIDES[$key]}"
done

normalize_path_for_wsl() {
  local raw="$1"
  if [[ -z "$raw" ]]; then
    return 0
  fi
  if [[ "$raw" == /* ]]; then
    printf '%s\n' "$raw"
    return 0
  fi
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

PIPELINE_MODE="${PIPELINE_MODE:-dynamic}"   # dynamic | static
PLAN_INDEX="${PLAN_INDEX:-0}"
MAX_INSTANCES="${MAX_INSTANCES:-1}"
MAX_ROUNDS="${MAX_ROUNDS:-5}"
LAMBDA_WEIGHT="${LAMBDA_WEIGHT:-0.5}"
CHIEF_MODEL_CLI="${CHIEF_MODEL_CLI:-${CHIEF_MODEL:-${OPENAI_MODEL:-gpt-5.2-medium}}}"
SWE_MODEL_CLI="${SWE_MODEL_CLI:-${SWE_MODEL:-${OPENAI_MODEL:-gpt-5.2-medium}}}"
SWEAGENT_ARGS="${SWEAGENT_ARGS:-}"
FRESH_RUN="${FRESH_RUN:-0}"
RESUME="${RESUME:-1}"
START_INDEX="${START_INDEX:-0}"
END_INDEX="${END_INDEX:-}"
INSTANCE_IDS="${INSTANCE_IDS:-}"
INSTANCES_PATH_RAW="${SWE_INSTANCES_PATH:-${SWEAGENT_INSTANCES_PATH:-$ASE_ROOT/datasets/swebench/test-00000-of-00001.parquet}}"
INSTANCES_PATH="$(normalize_path_for_wsl "$INSTANCES_PATH_RAW")"
SWE_SUBSET_DEFAULT="${SWEAGENT_SWEBENCH_SUBSET:-verified}"
SWE_SPLIT_DEFAULT="${SWEAGENT_SWEBENCH_SPLIT:-test}"
SWE_LOG_ROOT_RAW="${SWE_LOG_ROOT:-}"
if [[ -z "$SWE_LOG_ROOT_RAW" ]]; then
  if [[ "${SWE_SUBSET_DEFAULT,,}" == "verified" ]]; then
    SWE_LOG_ROOT_RAW="$ASE_ROOT/logs/swe_verified"
  else
    SWE_LOG_ROOT_RAW="$ASE_ROOT/logs/swe"
  fi
fi
LOG_ROOT="$(normalize_path_for_wsl "$SWE_LOG_ROOT_RAW")"
CHIEF_SWE_RUNS_ROOT_RAW="${CHIEF_SWE_RUNS_ROOT:-}"
if [[ -z "$CHIEF_SWE_RUNS_ROOT_RAW" ]]; then
  if [[ "${SWE_SUBSET_DEFAULT,,}" == "verified" ]]; then
    CHIEF_SWE_RUNS_ROOT_RAW="$CHIEF_SWE_ROOT/runs_verified"
  else
    CHIEF_SWE_RUNS_ROOT_RAW="$CHIEF_SWE_ROOT/runs"
  fi
fi
CHIEF_SWE_RUNS_ROOT="$(normalize_path_for_wsl "$CHIEF_SWE_RUNS_ROOT_RAW")"
export SWEAGENT_REPLAY_DEFAULT_MODEL="$SWE_MODEL_CLI"
export SWE_INSTANCES_PATH="$INSTANCES_PATH"
export SWEAGENT_INSTANCES_PATH="$INSTANCES_PATH"
export SWEAGENT_SWEBENCH_SUBSET="$SWE_SUBSET_DEFAULT"
export SWEAGENT_SWEBENCH_SPLIT="$SWE_SPLIT_DEFAULT"
export SWE_BENCH_DATASET="${SWE_BENCH_DATASET:-princeton-nlp/SWE-bench_Verified}"
export SWE_LOG_ROOT="$LOG_ROOT"
export CHIEF_SWE_RUNS_ROOT="$CHIEF_SWE_RUNS_ROOT"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SUMMARY_PATH="$LOG_ROOT/batch_swe_${PIPELINE_MODE}_summary_${TIMESTAMP}.jsonl"
mkdir -p "$LOG_ROOT"

preflight_check() {
  python - <<'PY'
import importlib.util
required = {
    "pyarrow": "python -m pip install pyarrow",
    "swerex": "python -m pip install \"swe-rex>=1.4.0\"",
}
missing = []
for name, hint in required.items():
    if importlib.util.find_spec(name) is None:
        missing.append((name, hint))
if missing:
    print("[batch] missing Python dependencies:")
    for name, hint in missing:
        print(f"  - {name}: {hint}")
    raise SystemExit(1)
PY

  if ! docker version >/dev/null 2>&1; then
    echo "[batch] docker is not usable from this shell"
    echo "[batch] make sure the local Docker daemon is running and this shell can access it"
    exit 1
  fi
}

append_summary() {
  local payload="$1"
  printf '%s\n' "$payload" >> "$SUMMARY_PATH"
}

sanitize_run_id() {
  python - "$1" <<'PY'
import re
import sys

value = sys.argv[1].strip()
token = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
print(token or "swe_instance")
PY
}

list_instance_ids() {
  if [[ -n "$INSTANCE_IDS" ]]; then
    python - "$INSTANCE_IDS" <<'PY'
import sys
raw = sys.argv[1]
for item in raw.split():
    item = item.strip()
    if item:
        print(item)
PY
    return 0
  fi

  python - "$INSTANCES_PATH" <<'PY'
from pathlib import Path
import json
import sys

path = Path(sys.argv[1])
suffix = path.suffix.lower()

def emit_jsonl(p: Path) -> None:
    with p.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            instance_id = str(row.get("instance_id") or "").strip()
            if instance_id:
                print(instance_id)

if suffix == ".jsonl":
    emit_jsonl(path)
elif suffix == ".json":
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        for row in payload:
            if isinstance(row, dict):
                instance_id = str(row.get("instance_id") or "").strip()
                if instance_id:
                    print(instance_id)
elif suffix == ".parquet":
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=["instance_id"])
    for value in table.column("instance_id").to_pylist():
        item = str(value or "").strip()
        if item:
            print(item)
else:
    raise SystemExit(f"Unsupported instances file: {path}")
PY
}

output_root_for_run() {
  local run_id="$1"
  echo "$LOG_ROOT/$run_id"
}

substrate_run_root() {
  local run_id="$1"
  echo "$CHIEF_SWE_RUNS_ROOT/$run_id"
}

static_result_file() {
  local output_root="$1"
  echo "$output_root/chief_replay/plan_${PLAN_INDEX}/replay_result.json"
}

dynamic_result_file() {
  local output_root="$1"
  echo "$output_root/chief_dynamic_replay/dynamic_rerank_summary.json"
}

pipeline_completed() {
  local output_root="$1"
  if [[ "$PIPELINE_MODE" == "dynamic" ]]; then
    [[ -f "$(dynamic_result_file "$output_root")" ]]
  else
    [[ -f "$(static_result_file "$output_root")" ]]
  fi
}

emit_existing_summary() {
  local run_id="$1"
  local instance_id="$2"
  local output_root="$3"
  if [[ "$PIPELINE_MODE" == "dynamic" ]]; then
    python - "$run_id" "$instance_id" "$(dynamic_result_file "$output_root")" <<'PY'
import json
import sys

run_id, instance_id, path = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.load(open(path, encoding="utf-8"))
print(json.dumps({
    "run_id": run_id,
    "instance_id": instance_id,
    "mode": "dynamic",
    "pipeline_status": "reused",
    "solved": bool(data.get("resolved_success", data.get("solved"))),
    "resolved_success": bool(data.get("resolved_success", data.get("solved"))),
    "stop_reason": data.get("stop_reason", ""),
    "rounds_executed": data.get("rounds_executed"),
    "skipped_completed": True,
}, ensure_ascii=False))
PY
  else
    python - "$run_id" "$instance_id" "$(static_result_file "$output_root")" <<'PY'
import json
import sys

run_id, instance_id, path = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.load(open(path, encoding="utf-8"))
print(json.dumps({
    "run_id": run_id,
    "instance_id": instance_id,
    "mode": "static",
    "pipeline_status": "reused",
    "status": data.get("status"),
    "patch_generated": bool(data.get("patch_generated")),
    "patch_evaluated": bool(data.get("patch_evaluated")),
    "resolved_success": bool(data.get("resolved_success")),
    "inject_step": data.get("inject_step"),
    "skipped_completed": True,
}, ensure_ascii=False))
PY
  fi
}

preflight_check

INSTANCE_FILE_COUNT="$(list_instance_ids | wc -l | tr -d ' ')"
if [[ -z "$INSTANCE_FILE_COUNT" || "$INSTANCE_FILE_COUNT" == "0" ]]; then
  echo "[batch] no SWE-bench instances found"
  exit 1
fi

echo "[batch] start mode=$PIPELINE_MODE instances=$INSTANCE_FILE_COUNT"
echo "[batch] instances -> $INSTANCES_PATH"
echo "[batch] summary -> $SUMMARY_PATH"
echo "[batch] max_instances=$MAX_INSTANCES plan_index=$PLAN_INDEX"

sample_index=0
while IFS= read -r instance_id; do
  [[ -n "$instance_id" ]] || continue
  sample_index=$((sample_index + 1))

  if (( sample_index - 1 < START_INDEX )); then
    continue
  fi
  if [[ -n "$END_INDEX" ]] && (( sample_index - 1 > END_INDEX )); then
    break
  fi

  run_id="$(sanitize_run_id "$instance_id")"
  output_root="$(output_root_for_run "$run_id")"
  substrate_root="$(substrate_run_root "$run_id")"

  echo
  echo "[batch][$sample_index/$INSTANCE_FILE_COUNT][$run_id] start instance=$instance_id"

  if [[ "$FRESH_RUN" == "1" ]]; then
    rm -rf "$output_root" "$substrate_root"
  elif [[ "$RESUME" != "1" ]]; then
    rm -rf "$output_root/chief" "$output_root/chief_replay" "$output_root/chief_dynamic_replay"
    rm -rf "$substrate_root/replay"
  fi

  if [[ "$FRESH_RUN" != "1" && "$RESUME" == "1" ]] && pipeline_completed "$output_root"; then
    echo "[batch][$sample_index/$INSTANCE_FILE_COUNT][$run_id] skip completed sample"
    append_summary "$(emit_existing_summary "$run_id" "$instance_id" "$output_root")"
    continue
  fi

  pipeline_status="ok"
  solved="false"
  stop_reason=""
  rounds_executed=""
  replay_status=""
  patch_generated=""
  patch_evaluated=""
  resolved=""
  final_file=""

  if [[ "$PIPELINE_MODE" == "dynamic" ]]; then
    echo "[batch][$sample_index/$INSTANCE_FILE_COUNT][$run_id][chief+dynamic] launch"
if ! python -m syndebug.chief.chief_swe_dynamic_replay_runner \
      --run-id "$run_id" \
      --instance-id "$instance_id" \
      --max-instances "$MAX_INSTANCES" \
      --sweagent-args "$SWEAGENT_ARGS" \
      --chief-model "$CHIEF_MODEL_CLI" \
      --results-root "$output_root" \
      --max-rounds "$MAX_ROUNDS" \
      --lambda-weight "$LAMBDA_WEIGHT" \
      --reuse-record \
      --reuse-chief-output </dev/null; then
      if [[ -f "$(dynamic_result_file "$output_root")" ]]; then
        pipeline_status="ok_with_artifacts"
        echo "[batch][$sample_index/$INSTANCE_FILE_COUNT][$run_id][chief+dynamic] nonzero exit, but summary exists; continue"
      else
        pipeline_status="error"
        echo "[batch][$sample_index/$INSTANCE_FILE_COUNT][$run_id][chief+dynamic] failed"
      fi
    fi
    final_file="$(dynamic_result_file "$output_root")"
    if [[ -f "$final_file" ]]; then
      readarray -t summary_fields < <(python - "$final_file" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print("true" if data.get("solved") else "false")
print("true" if data.get("resolved_success", data.get("solved")) else "false")
print(str(data.get("stop_reason", "")))
print(str(data.get("rounds_executed", "")))
PY
)
      solved="${summary_fields[0]:-false}"
      resolved="${summary_fields[1]:-false}"
      stop_reason="${summary_fields[2]:-}"
      rounds_executed="${summary_fields[3]:-}"
    fi
    append_summary "$(python - "$run_id" "$instance_id" "$pipeline_status" "$solved" "$resolved" "$stop_reason" "$rounds_executed" "$final_file" <<'PY'
import json, sys
print(json.dumps({
    "run_id": sys.argv[1],
    "instance_id": sys.argv[2],
    "mode": "dynamic",
    "pipeline_status": sys.argv[3],
    "solved": sys.argv[4] == "true",
    "resolved_success": sys.argv[5] == "true",
    "stop_reason": sys.argv[6],
    "rounds_executed": int(sys.argv[7]) if sys.argv[7] else None,
    "summary_file": sys.argv[8] or None,
}, ensure_ascii=False))
PY
)"
    echo "[batch][$sample_index/$INSTANCE_FILE_COUNT][$run_id][chief+dynamic] done status=$pipeline_status resolved_success=${resolved:-false} stop_reason=${stop_reason:-unknown} rounds=${rounds_executed:-unknown}"
  else
    echo "[batch][$sample_index/$INSTANCE_FILE_COUNT][$run_id][chief+replay] launch"
if ! python -m syndebug.chief.chief_swe_replay_runner \
      --run-id "$run_id" \
      --instance-id "$instance_id" \
      --max-instances "$MAX_INSTANCES" \
      --sweagent-args "$SWEAGENT_ARGS" \
      --chief-model "$CHIEF_MODEL_CLI" \
      --plan-index "$PLAN_INDEX" \
      --results-root "$output_root" \
      --reuse-record \
      --reuse-chief-output </dev/null; then
      if [[ -f "$(static_result_file "$output_root")" ]]; then
        pipeline_status="ok_with_artifacts"
        echo "[batch][$sample_index/$INSTANCE_FILE_COUNT][$run_id][chief+replay] nonzero exit, but replay_result exists; continue"
      else
        pipeline_status="error"
        echo "[batch][$sample_index/$INSTANCE_FILE_COUNT][$run_id][chief+replay] failed"
      fi
    fi
    final_file="$(static_result_file "$output_root")"
    if [[ -f "$final_file" ]]; then
      readarray -t summary_fields < <(python - "$final_file" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print(str(data.get("status", "")))
print("true" if data.get("patch_generated") else "false")
print("true" if data.get("patch_evaluated") else "false")
print("true" if data.get("resolved_success") else "false")
print(str(data.get("inject_step", "")))
PY
)
      replay_status="${summary_fields[0]:-}"
      patch_generated="${summary_fields[1]:-false}"
      patch_evaluated="${summary_fields[2]:-false}"
      resolved="${summary_fields[3]:-false}"
    fi
    append_summary "$(python - "$run_id" "$instance_id" "$pipeline_status" "$replay_status" "$patch_generated" "$patch_evaluated" "$resolved" "$final_file" <<'PY'
import json, sys
print(json.dumps({
    "run_id": sys.argv[1],
    "instance_id": sys.argv[2],
    "mode": "static",
    "pipeline_status": sys.argv[3],
    "status": sys.argv[4],
    "patch_generated": sys.argv[5] == "true",
    "patch_evaluated": sys.argv[6] == "true",
    "resolved_success": sys.argv[7] == "true",
    "summary_file": sys.argv[8] or None,
}, ensure_ascii=False))
PY
)"
    echo "[batch][$sample_index/$INSTANCE_FILE_COUNT][$run_id][chief+replay] done status=$pipeline_status replay_status=${replay_status:-unknown} resolved_success=${resolved:-false}"
  fi
done < <(list_instance_ids)

echo
echo "[batch] finished summary=$SUMMARY_PATH"
