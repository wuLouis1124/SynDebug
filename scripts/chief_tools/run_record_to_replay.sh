#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash CHIEF/scripts/run_record_to_replay.sh --index <int> [options]

End-to-end pipeline:
  1) GAIA record run
  2) CHIEF generation on llm_record.jsonl
  3) map_llm_to_injection
  4) GAIA replay plans in order (stop at first success)

Required:
  --index <int>                 GAIA sample index

Optional:
  --level <int>                 GAIA level (default: 3)
  --year <str>                  GAIA year (default: 2023)
  --split <str>                 GAIA split (default: validation)
  --model <str>                 GAIA model for record/replay (default: deepseek-v3.2)
  --chief-model <str>           CHIEF model (default: same as --model)
  --runs-subdir <path>          GAIA runs subdir (default: runs/m1_gaia_one)
  --record-run-id <str>         GAIA record run id
  --replay-run-id <str>         GAIA replay run id
  --plan-sample-idx <int>       Mapping sample index (default: 0)
  --plan-index <int>            Mapping plan index (optional; default runs all plans in order)
  --python <exe>                Python executable (default: python)
  -h, --help                    Show this help

Notes:
  - Run from any directory; script resolves project root automatically.
  - Requires OPENAI_API_KEY / env setup compatible with CHIEF_gaia and CHIEF.
  - CHIEF outputs are stored per sample under: CHIEF/results/CHIEF/<record_run_id>/
  - Pipeline summary is written to: CHIEF/results/CHIEF/<record_run_id>/pipeline_status.json
EOF
}

INDEX=""
LEVEL="3"
YEAR="2023"
SPLIT="validation"
MODEL="deepseek-v3.2"
CHIEF_MODEL=""
RUNS_SUBDIR="runs/m1_gaia_one"
RECORD_RUN_ID=""
REPLAY_RUN_ID=""
PLAN_SAMPLE_IDX="0"
PLAN_INDEX=""
PYTHON_BIN="python"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --index) INDEX="$2"; shift 2 ;;
    --level) LEVEL="$2"; shift 2 ;;
    --year) YEAR="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --chief-model) CHIEF_MODEL="$2"; shift 2 ;;
    --runs-subdir) RUNS_SUBDIR="$2"; shift 2 ;;
    --record-run-id) RECORD_RUN_ID="$2"; shift 2 ;;
    --replay-run-id) REPLAY_RUN_ID="$2"; shift 2 ;;
    --plan-sample-idx) PLAN_SAMPLE_IDX="$2"; shift 2 ;;
    --plan-index) PLAN_INDEX="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERR] Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$INDEX" ]]; then
  echo "[ERR] --index is required." >&2
  usage
  exit 1
fi

if [[ -z "$CHIEF_MODEL" ]]; then
  CHIEF_MODEL="$MODEL"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CHIEF_DIR="$REPO_ROOT/CHIEF"
GAIA_DIR="$REPO_ROOT/CHIEF_gaia"

TS="$(date +%m%d_%H%M%S)"
if [[ -z "$RECORD_RUN_ID" ]]; then
  RECORD_RUN_ID="record_l${LEVEL}_i${INDEX}_${TS}"
fi

echo "=== Config ==="
echo "REPO_ROOT       : $REPO_ROOT"
echo "GAIA_DIR        : $GAIA_DIR"
echo "CHIEF_DIR       : $CHIEF_DIR"
echo "INDEX/LEVEL     : $INDEX / $LEVEL"
echo "YEAR/SPLIT      : $YEAR / $SPLIT"
echo "MODEL           : $MODEL"
echo "CHIEF_MODEL     : $CHIEF_MODEL"
echo "RUNS_SUBDIR     : $RUNS_SUBDIR"
echo "RECORD_RUN_ID   : $RECORD_RUN_ID"
echo "PLAN_SAMPLE_IDX : $PLAN_SAMPLE_IDX"
if [[ -n "$PLAN_INDEX" ]]; then
  echo "PLAN_INDEX      : $PLAN_INDEX (single-plan mode)"
else
  echo "PLAN_INDEX      : <all mapped plans, ordered>"
fi
echo

echo "=== 1) GAIA record ==="
(
  cd "$GAIA_DIR"
  "$PYTHON_BIN" main.py \
    --dbg_mode record \
    --index "$INDEX" \
    --level "$LEVEL" \
    --year "$YEAR" \
    --split "$SPLIT" \
    --model "$MODEL" \
    --runs_subdir "$RUNS_SUBDIR" \
    --dbg_run_id "$RECORD_RUN_ID"
)

RECORD_DIR="$GAIA_DIR/$RUNS_SUBDIR/$RECORD_RUN_ID/record"
LLM_RECORD="$RECORD_DIR/llm/llm_record.jsonl"
LLM_STEP_MAP="$RECORD_DIR/llm/llm_step_map.jsonl"
META_JSON="$RECORD_DIR/meta.json"

for f in "$RECORD_DIR" "$LLM_RECORD" "$LLM_STEP_MAP" "$META_JSON"; do
  if [[ ! -e "$f" ]]; then
    echo "[ERR] Expected artifact missing: $f" >&2
    exit 1
  fi
done

echo "Record dir       : $RECORD_DIR"
echo "LLM record       : $LLM_RECORD"
echo "LLM step map     : $LLM_STEP_MAP"
echo

echo "=== 2) CHIEF on llm_record ==="
CHIEF_SAMPLE_DIR="$CHIEF_DIR/results/CHIEF/$RECORD_RUN_ID"
(
  cd "$CHIEF_DIR"
  "$PYTHON_BIN" CHIEF.py \
    --llm_record "$LLM_RECORD" \
    --model "$CHIEF_MODEL" \
    --results_root "$CHIEF_DIR/results/CHIEF" \
    --out_tag "$RECORD_RUN_ID"
)

mapfile -t CHIEF_OUT < <(
  "$PYTHON_BIN" - "$CHIEF_SAMPLE_DIR" <<'PY'
import sys
from pathlib import Path

sample_dir = Path(sys.argv[1]).resolve()
jsonls = [p for p in sample_dir.glob("results_CHIEF_*_GAIA_LLM_RECORD.jsonl")]
summaries = list(sample_dir.glob("results_CHIEF_*_GAIA_LLM_RECORD_summary.json"))

if not jsonls:
    raise SystemExit(f"No CHIEF per-sample result jsonl found under: {sample_dir}")

jsonls.sort(key=lambda p: p.stat().st_mtime, reverse=True)
summaries.sort(key=lambda p: p.stat().st_mtime, reverse=True)

print(str(jsonls[0].resolve()))
print(str(summaries[0].resolve()) if summaries else "")
PY
)

CHIEF_RESULT_JSONL="${CHIEF_OUT[0]}"
CHIEF_RESULT_SUMMARY="${CHIEF_OUT[1]:-}"

if [[ ! -f "$CHIEF_RESULT_JSONL" ]]; then
  echo "[ERR] CHIEF result jsonl not found: $CHIEF_RESULT_JSONL" >&2
  exit 1
fi

echo "CHIEF result jsonl : $CHIEF_RESULT_JSONL"
if [[ -n "$CHIEF_RESULT_SUMMARY" ]]; then
  echo "CHIEF summary json : $CHIEF_RESULT_SUMMARY"
fi
echo "CHIEF sample dir   : $CHIEF_SAMPLE_DIR"
echo

echo "=== 3) Map LLM step -> replay injection ==="
MAP_STEM="injection_mapping_${RECORD_RUN_ID}_${TS}"
MAP_JSON="$CHIEF_SAMPLE_DIR/${MAP_STEM}.json"
MAP_JSONL="$CHIEF_SAMPLE_DIR/${MAP_STEM}.jsonl"
PAYLOAD_DIR="$CHIEF_SAMPLE_DIR/payloads_${TS}"

"$PYTHON_BIN" "$CHIEF_DIR/scripts/map_llm_to_injection.py" \
  --chief_result "$CHIEF_RESULT_JSONL" \
  --llm_step_map "$LLM_STEP_MAP" \
  --record_dir "$RECORD_DIR" \
  --main_py "$GAIA_DIR/main.py" \
  --out_json "$MAP_JSON" \
  --out_jsonl "$MAP_JSONL" \
  --payload_dir "$PAYLOAD_DIR"

if [[ ! -f "$MAP_JSON" ]]; then
  echo "[ERR] Mapping json not found: $MAP_JSON" >&2
  exit 1
fi

TASK_ID="$("$PYTHON_BIN" - "$META_JSON" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    meta = json.load(f)
print(meta.get("task_id", ""))
PY
)"

mapfile -t PLAN_ROWS < <(
  "$PYTHON_BIN" - "$MAP_JSON" "$PLAN_SAMPLE_IDX" "$PLAN_INDEX" <<'PY'
import json
import os
import sys

map_json = sys.argv[1]
sample_idx = int(sys.argv[2])
plan_index_arg = sys.argv[3].strip()
single_plan_mode = bool(plan_index_arg)

with open(map_json, "r", encoding="utf-8") as f:
    obj = json.load(f)

samples = obj.get("samples", [])
if sample_idx < 0 or sample_idx >= len(samples):
    raise SystemExit(f"sample index out of range: {sample_idx} (num_samples={len(samples)})")

plans = samples[sample_idx].get("plans", [])
if not isinstance(plans, list):
    plans = []

selected = []
if single_plan_mode:
    idx = int(plan_index_arg)
    if idx < 0 or idx >= len(plans):
        raise SystemExit(f"plan index out of range: {idx} (num_plans={len(plans)})")
    selected = [plans[idx]]
else:
    selected = plans

rows = []
for i, plan in enumerate(selected):
    if not isinstance(plan, dict):
        continue
    plan_idx = int(plan.get("plan_index", i))
    mapped = bool(plan.get("mapped"))
    cutoff = plan.get("recommended_cutoff")
    payload = plan.get("payload_json_path")
    llm_step_idx = plan.get("llm_step_idx")
    llm_inject_spec_path = plan.get("llm_inject_spec_path")
    if not payload:
        if single_plan_mode:
            raise SystemExit("payload_json_path is missing for selected plan.")
        continue
    if not os.path.isabs(payload):
        payload = os.path.abspath(payload)
    if llm_inject_spec_path:
        if not os.path.isabs(llm_inject_spec_path):
            llm_inject_spec_path = os.path.abspath(llm_inject_spec_path)
    else:
        llm_inject_spec_path = ""
    if single_plan_mode:
        if not mapped:
            raise SystemExit("selected plan is not mapped to runtime cutoff.")
        if cutoff is None:
            raise SystemExit("recommended_cutoff is missing for selected plan.")
    if (not mapped) or (cutoff is None):
        continue
    rows.append((plan_idx, llm_step_idx, int(cutoff), payload, llm_inject_spec_path))

if not rows:
    mode = "single-plan" if single_plan_mode else "all-plan"
    raise SystemExit(f"no runnable mapped plans found in {mode} mode")

for row in rows:
    plan_idx, llm_step_idx, cutoff, payload, llm_inject_spec_path = row
    llm_step_text = "" if llm_step_idx is None else str(llm_step_idx)
    print(f"{plan_idx}\t{llm_step_text}\t{cutoff}\t{payload}\t{llm_inject_spec_path}")
PY
)

echo "Mapping json       : $MAP_JSON"
echo "Task id            : $TASK_ID"
if [[ -n "$PLAN_INDEX" ]]; then
  echo "Plan mode          : single plan (${PLAN_INDEX})"
else
  echo "Plan mode          : ordered all mapped plans (early stop on success)"
fi
echo "Runnable plans     : ${#PLAN_ROWS[@]}"
echo

SUCCESS="false"
SUCCESS_PLAN_INDEX=""
SUCCESS_LLM_STEP=""
SUCCESS_RUN_ID=""
LAST_REPLAY_RUN_ID=""
LAST_PAYLOAD_JSON=""
LAST_CUTOFF=""
LAST_LLM_INJECT_SPEC_JSON=""

echo "=== 4) GAIA replay plans ==="
for row in "${PLAN_ROWS[@]}"; do
  IFS=$'\t' read -r CUR_PLAN_INDEX CUR_LLM_STEP_IDX CUR_CUTOFF CUR_PAYLOAD_JSON CUR_LLM_INJECT_SPEC_JSON <<<"$row"
  if [[ ! -f "$CUR_PAYLOAD_JSON" ]]; then
    echo "[ERR] Payload json does not exist: $CUR_PAYLOAD_JSON" >&2
    exit 1
  fi
  if [[ -n "${CUR_LLM_INJECT_SPEC_JSON:-}" && ! -f "$CUR_LLM_INJECT_SPEC_JSON" ]]; then
    echo "[ERR] LLM inject spec json does not exist: $CUR_LLM_INJECT_SPEC_JSON" >&2
    exit 1
  fi

  if [[ -n "$REPLAY_RUN_ID" ]]; then
    if [[ "${#PLAN_ROWS[@]}" -gt 1 ]]; then
      CUR_REPLAY_RUN_ID="${REPLAY_RUN_ID}_p${CUR_PLAN_INDEX}"
    else
      CUR_REPLAY_RUN_ID="$REPLAY_RUN_ID"
    fi
  else
    CUR_REPLAY_RUN_ID="replay_l${LEVEL}_i${INDEX}_t${CUR_CUTOFF}_p${CUR_PLAN_INDEX}_${TS}"
  fi

  echo "--- Replay attempt: plan=${CUR_PLAN_INDEX}, llm_step=${CUR_LLM_STEP_IDX:-unknown}, cutoff=${CUR_CUTOFF}"
  echo "Payload            : $CUR_PAYLOAD_JSON"
  echo "Replay run id      : $CUR_REPLAY_RUN_ID"

  if ! (
    cd "$GAIA_DIR"
    cmd=(
      "$PYTHON_BIN" main.py \
      --dbg_mode replay \
      --index "$INDEX" \
      --level "$LEVEL" \
      --year "$YEAR" \
      --split "$SPLIT" \
      --model "$MODEL" \
      --runs_subdir "$RUNS_SUBDIR" \
      --dbg_record_dir "$RECORD_DIR" \
      --dbg_cutoff "$CUR_CUTOFF" \
      --dbg_edit_as_input "@$CUR_PAYLOAD_JSON" \
      --dbg_run_id "$CUR_REPLAY_RUN_ID"
    )
    if [[ -n "${CUR_LLM_INJECT_SPEC_JSON:-}" ]]; then
      cmd+=(--dbg_llm_inject_spec "@$CUR_LLM_INJECT_SPEC_JSON")
    fi
    "${cmd[@]}"
  ); then
    echo "[WARN] Replay run failed for plan=${CUR_PLAN_INDEX}; continue to next plan."
    continue
  fi

  LAST_REPLAY_RUN_ID="$CUR_REPLAY_RUN_ID"
  LAST_PAYLOAD_JSON="$CUR_PAYLOAD_JSON"
  LAST_CUTOFF="$CUR_CUTOFF"
  LAST_LLM_INJECT_SPEC_JSON="${CUR_LLM_INJECT_SPEC_JSON:-}"

  EVAL_JSON="$GAIA_DIR/$RUNS_SUBDIR/${TASK_ID}.eval.json"
  if [[ ! -f "$EVAL_JSON" ]]; then
    echo "[WARN] Eval json missing after replay: $EVAL_JSON"
    continue
  fi

  EVAL_MATCH="$("$PYTHON_BIN" - "$EVAL_JSON" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    obj = json.load(f)
value = obj.get("evaluation_match")
if value is True:
    print("true")
elif value is False:
    print("false")
else:
    print("null")
PY
)"
  echo "Evaluation match   : $EVAL_MATCH"

  if [[ "$EVAL_MATCH" == "true" ]]; then
    SUCCESS="true"
    SUCCESS_PLAN_INDEX="$CUR_PLAN_INDEX"
    SUCCESS_LLM_STEP="$CUR_LLM_STEP_IDX"
    SUCCESS_RUN_ID="$CUR_REPLAY_RUN_ID"
    echo "Early stop         : success on plan=${CUR_PLAN_INDEX}"
    break
  fi
done

RESULT_JSON="$GAIA_DIR/$RUNS_SUBDIR/${TASK_ID}.result.json"
FINAL_EVAL_JSON="$GAIA_DIR/$RUNS_SUBDIR/${TASK_ID}.eval.json"

if [[ "$SUCCESS" == "true" ]]; then
  REPLAY_RECORD_DIR="$GAIA_DIR/$RUNS_SUBDIR/$SUCCESS_RUN_ID/record"
else
  REPLAY_RECORD_DIR="$GAIA_DIR/$RUNS_SUBDIR/$LAST_REPLAY_RUN_ID/record"
fi

STATUS_JSON="$CHIEF_SAMPLE_DIR/pipeline_status.json"
"$PYTHON_BIN" - "$STATUS_JSON" \
  "$INDEX" "$LEVEL" "$YEAR" "$SPLIT" \
  "$MODEL" "$CHIEF_MODEL" \
  "$RECORD_RUN_ID" "$TASK_ID" "$SUCCESS" \
  "${SUCCESS_PLAN_INDEX:-}" "${SUCCESS_LLM_STEP:-}" \
  "${SUCCESS_RUN_ID:-}" "${LAST_REPLAY_RUN_ID:-}" \
  "$REPLAY_RECORD_DIR" \
  "$CHIEF_RESULT_JSONL" "${CHIEF_RESULT_SUMMARY:-}" \
  "$MAP_JSON" "$MAP_JSONL" "$PAYLOAD_DIR" \
  "$RESULT_JSON" "$FINAL_EVAL_JSON" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    out_json,
    index,
    level,
    year,
    split_name,
    model,
    chief_model,
    record_run_id,
    task_id,
    success_raw,
    success_plan_index,
    success_llm_step,
    success_run_id,
    last_replay_run_id,
    replay_record_dir,
    chief_result_jsonl,
    chief_result_summary,
    map_json,
    map_jsonl,
    payload_dir,
    result_json,
    eval_json,
) = sys.argv[1:]

success = str(success_raw).strip().lower() == "true"
status = {
    "pipeline_completed": True,
    "replay_success": success,
    "gaia_index": int(index),
    "gaia_level": int(level),
    "gaia_year": str(year),
    "gaia_split": str(split_name),
    "model": str(model),
    "chief_model": str(chief_model),
    "record_run_id": str(record_run_id),
    "task_id": str(task_id),
    "success_plan_index": int(success_plan_index) if str(success_plan_index).strip().isdigit() else None,
    "success_llm_step": int(success_llm_step) if str(success_llm_step).strip().isdigit() else None,
    "success_run_id": str(success_run_id) if str(success_run_id).strip() else None,
    "last_replay_run_id": str(last_replay_run_id) if str(last_replay_run_id).strip() else None,
    "replay_record_dir": str(replay_record_dir),
    "chief_result_jsonl": str(chief_result_jsonl),
    "chief_result_summary": str(chief_result_summary) if str(chief_result_summary).strip() else None,
    "mapping_json": str(map_json),
    "mapping_jsonl": str(map_jsonl),
    "payload_dir": str(payload_dir),
    "replay_result_json": str(result_json),
    "replay_eval_json": str(eval_json),
    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
}

out_path = Path(out_json)
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
PY

echo
echo "=== Done ==="
echo "Record dir         : $RECORD_DIR"
echo "Replay record dir  : $REPLAY_RECORD_DIR"
echo "CHIEF result jsonl : $CHIEF_RESULT_JSONL"
echo "Mapping json       : $MAP_JSON"
if [[ "$SUCCESS" == "true" ]]; then
  echo "Replay status      : SUCCESS"
  echo "Success plan index : $SUCCESS_PLAN_INDEX"
  echo "Success llm step   : ${SUCCESS_LLM_STEP:-unknown}"
  echo "Replay run id      : $SUCCESS_RUN_ID"
else
  echo "Replay status      : NOT SOLVED (all runnable plans tried)"
  echo "Last cutoff        : ${LAST_CUTOFF:-unknown}"
  echo "Last payload json  : ${LAST_PAYLOAD_JSON:-unknown}"
  echo "Last replay run id : ${LAST_REPLAY_RUN_ID:-unknown}"
fi
echo "Replay result json : $RESULT_JSON"
echo "Replay eval json   : $FINAL_EVAL_JSON"
if [[ -n "${LAST_LLM_INJECT_SPEC_JSON:-}" ]]; then
  echo "LLM inject spec    : $LAST_LLM_INJECT_SPEC_JSON"
fi
echo "Pipeline status    : $STATUS_JSON"
