#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/chief_tools/run_record_to_replay_swe.sh --instance-id <id> [options]

End-to-end pipeline:
  1) SWE record run
  2) CHIEF generation on record llm_record.jsonl
  3) map_chief_to_swe_injection
  4) SWE replay plans in order (stop at first success)

Required:
  --instance-id <str>           SWE-bench instance id

Optional:
  --record-run-id <str>         SWE run_id for both record/replay
  --max-instances <int>         record max_instances (default: 1)
  --model <str>                 SWE model (default: gpt-4.1-nano)
  --chief-model <str>           CHIEF model (default: same as --model)
  --cost-limit <num>            per-instance cost limit in sweagent args (default: 10)
  --sweagent-args <str>         full sweagent args override (if set, model/cost-limit auto args are ignored)
  --plan-sample-idx <int>       mapped sample index (default: 0)
  --plan-index <int>            mapped plan index; default runs all mapped plans
  --python <exe>                Python executable (default: python)
  --results-root <path>         CHIEF results root (default: results/CHIEF)
  -h, --help                    show help
EOF
}

INSTANCE_ID=""
RECORD_RUN_ID=""
MAX_INSTANCES="1"
MODEL="gpt-4.1-nano"
CHIEF_MODEL=""
COST_LIMIT="10"
SWEAGENT_ARGS=""
PLAN_SAMPLE_IDX="0"
PLAN_INDEX=""
PYTHON_BIN="python"
RESULTS_ROOT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --instance-id) INSTANCE_ID="$2"; shift 2 ;;
    --record-run-id) RECORD_RUN_ID="$2"; shift 2 ;;
    --max-instances) MAX_INSTANCES="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --chief-model) CHIEF_MODEL="$2"; shift 2 ;;
    --cost-limit) COST_LIMIT="$2"; shift 2 ;;
    --sweagent-args) SWEAGENT_ARGS="$2"; shift 2 ;;
    --plan-sample-idx) PLAN_SAMPLE_IDX="$2"; shift 2 ;;
    --plan-index) PLAN_INDEX="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --results-root) RESULTS_ROOT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERR] Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$INSTANCE_ID" ]]; then
  echo "[ERR] --instance-id is required." >&2
  usage
  exit 1
fi

if [[ -z "$CHIEF_MODEL" ]]; then
  CHIEF_MODEL="$MODEL"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
SWE_DIR="$REPO_ROOT"
CHIEF_DIR="$REPO_ROOT/src/syndebug/pipeline/legacy_chief"

if [[ -z "$RESULTS_ROOT" ]]; then
  RESULTS_ROOT="$REPO_ROOT/results/CHIEF"
fi

TS="$(date +%m%d_%H%M%S)"
if [[ -z "$RECORD_RUN_ID" ]]; then
  SAFE_INSTANCE="${INSTANCE_ID//[^A-Za-z0-9._-]/_}"
  RECORD_RUN_ID="record_${SAFE_INSTANCE}_${TS}"
fi

if [[ -z "$SWEAGENT_ARGS" ]]; then
  INSTANCE_FILE="$REPO_ROOT/datasets/swebench/instances_${INSTANCE_ID}.jsonl"
  if [[ -f "$INSTANCE_FILE" ]]; then
    SWEAGENT_ARGS="--agent.model.name ${MODEL} --agent.model.per_instance_cost_limit ${COST_LIMIT} --instances.type file --instances.path ${INSTANCE_FILE} --instances.filter ${INSTANCE_ID} --instances.slice :1"
  else
    SWEAGENT_ARGS="--agent.model.name ${MODEL} --agent.model.per_instance_cost_limit ${COST_LIMIT}"
  fi
fi

echo "=== Config ==="
echo "REPO_ROOT       : $REPO_ROOT"
echo "SWE_DIR         : $SWE_DIR"
echo "CHIEF_DIR       : $CHIEF_DIR"
echo "INSTANCE_ID     : $INSTANCE_ID"
echo "RECORD_RUN_ID   : $RECORD_RUN_ID"
echo "MAX_INSTANCES   : $MAX_INSTANCES"
echo "MODEL           : $MODEL"
echo "CHIEF_MODEL     : $CHIEF_MODEL"
echo "SWEAGENT_ARGS   : $SWEAGENT_ARGS"
echo "PLAN_SAMPLE_IDX : $PLAN_SAMPLE_IDX"
if [[ -n "$PLAN_INDEX" ]]; then
  echo "PLAN_INDEX      : $PLAN_INDEX (single-plan mode)"
else
  echo "PLAN_INDEX      : <all mapped plans, ordered>"
fi
echo

echo "=== 1) SWE record ==="
(
  cd "$SWE_DIR"
  "$PYTHON_BIN" -m sweagent_replay_lab record \
    --run_id "$RECORD_RUN_ID" \
    --instance_id "$INSTANCE_ID" \
    --max_instances "$MAX_INSTANCES" \
    --sweagent_args "$SWEAGENT_ARGS"
)

RECORD_DIR="$SWE_DIR/runs/$RECORD_RUN_ID/record"
LLM_RECORD="$RECORD_DIR/llm_record.jsonl"
RECORD_MANIFEST="$RECORD_DIR/manifest.json"
for f in "$RECORD_DIR" "$LLM_RECORD" "$RECORD_MANIFEST"; do
  if [[ ! -e "$f" ]]; then
    echo "[ERR] Expected artifact missing: $f" >&2
    exit 1
  fi
done

echo "Record dir         : $RECORD_DIR"
echo "LLM record         : $LLM_RECORD"
echo

echo "=== 2) CHIEF on llm_record ==="
CHIEF_SAMPLE_DIR="$RESULTS_ROOT/$RECORD_RUN_ID"
(
  cd "$CHIEF_DIR"
  "$PYTHON_BIN" "$CHIEF_DIR/CHIEF.py" \
    --llm_record "$LLM_RECORD" \
    --model "$CHIEF_MODEL" \
    --results_root "$RESULTS_ROOT" \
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

echo "=== 3) Map CHIEF plans -> SWE replay ==="
MAP_STEM="swe_injection_mapping_${RECORD_RUN_ID}_${TS}"
MAP_JSON="$CHIEF_SAMPLE_DIR/${MAP_STEM}.json"
MAP_JSONL="$CHIEF_SAMPLE_DIR/${MAP_STEM}.jsonl"
PAYLOAD_DIR="$CHIEF_SAMPLE_DIR/swe_payloads_${TS}"

"$PYTHON_BIN" "$CHIEF_DIR/scripts/map_chief_to_swe_injection.py" \
  --chief_result "$CHIEF_RESULT_JSONL" \
  --record_run_id "$RECORD_RUN_ID" \
  --out_json "$MAP_JSON" \
  --out_jsonl "$MAP_JSONL" \
  --payload_dir "$PAYLOAD_DIR"

if [[ ! -f "$MAP_JSON" ]]; then
  echo "[ERR] Mapping json not found: $MAP_JSON" >&2
  exit 1
fi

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
    llm_step_idx = plan.get("llm_step_idx")
    payload = plan.get("payload_json_path")
    mapped = bool(plan.get("mapped"))
    if not payload:
        continue
    if not os.path.isabs(payload):
        payload = os.path.abspath(payload)
    if not mapped or llm_step_idx is None:
        if single_plan_mode:
            raise SystemExit("selected plan is not runnable (missing mapped llm_step_idx).")
        continue
    rows.append((plan_idx, int(llm_step_idx), payload))

if not rows:
    mode = "single-plan" if single_plan_mode else "all-plan"
    raise SystemExit(f"no runnable mapped plans found in {mode} mode")

for row in rows:
    print(f"{row[0]}\t{row[1]}\t{row[2]}")
PY
)

echo "Mapping json       : $MAP_JSON"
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
LAST_PLAN_INDEX=""
LAST_LLM_STEP=""
LAST_PAYLOAD_JSON=""

echo "=== 4) SWE replay plans ==="
for row in "${PLAN_ROWS[@]}"; do
  IFS=$'\t' read -r CUR_PLAN_INDEX CUR_LLM_STEP CUR_PAYLOAD_JSON <<<"$row"
  if [[ ! -f "$CUR_PAYLOAD_JSON" ]]; then
    echo "[ERR] Payload json does not exist: $CUR_PAYLOAD_JSON" >&2
    exit 1
  fi

  echo "--- Replay attempt: plan=${CUR_PLAN_INDEX}, llm_step=${CUR_LLM_STEP}"
  echo "Payload            : $CUR_PAYLOAD_JSON"

  if ! "$PYTHON_BIN" - "$PYTHON_BIN" "$SWE_DIR" "$RECORD_RUN_ID" "$CUR_LLM_STEP" "$CUR_PAYLOAD_JSON" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

pybin, swe_dir, run_id, inject_step, payload_json = sys.argv[1:]
payload = json.loads(Path(payload_json).read_text(encoding="utf-8"))
rewrite_text = str(payload.get("rewrite_text", "") or "")
inject_text = str(payload.get("inject_text", "") or "")
if not rewrite_text.strip():
    raise SystemExit("payload.rewrite_text is empty")
if not inject_text.strip():
    raise SystemExit("payload.inject_text is empty")
cmd = [
    pybin,
    "-m",
    "sweagent_replay_lab",
    "replay",
    "--run_id",
    run_id,
    "--inject_step",
    str(int(inject_step)),
    "--inject_mode",
    "rewrite_prev_and_replace_input",
    "--rewrite_text",
    rewrite_text,
    "--inject_text",
    inject_text,
]
res = subprocess.run(cmd, cwd=swe_dir)
raise SystemExit(res.returncode)
PY
  then
    echo "[WARN] Replay failed for plan=${CUR_PLAN_INDEX}; continue to next plan."
    LAST_PLAN_INDEX="$CUR_PLAN_INDEX"
    LAST_LLM_STEP="$CUR_LLM_STEP"
    LAST_PAYLOAD_JSON="$CUR_PAYLOAD_JSON"
    continue
  fi

  LAST_PLAN_INDEX="$CUR_PLAN_INDEX"
  LAST_LLM_STEP="$CUR_LLM_STEP"
  LAST_PAYLOAD_JSON="$CUR_PAYLOAD_JSON"

  REPLAY_MANIFEST="$SWE_DIR/runs/$RECORD_RUN_ID/replay/manifest.json"
  if [[ ! -f "$REPLAY_MANIFEST" ]]; then
    echo "[WARN] Replay manifest missing: $REPLAY_MANIFEST"
    continue
  fi

  REPLAY_STATUS="$("$PYTHON_BIN" - "$REPLAY_MANIFEST" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    m = json.load(f)
resolved = m.get("resolved")
failure = m.get("failure")
if resolved is True or failure is False:
    print("true")
else:
    print("false")
PY
)"
  echo "Replay solved?     : $REPLAY_STATUS"

  if [[ "$REPLAY_STATUS" == "true" ]]; then
    SUCCESS="true"
    SUCCESS_PLAN_INDEX="$CUR_PLAN_INDEX"
    SUCCESS_LLM_STEP="$CUR_LLM_STEP"
    echo "Early stop         : success on plan=${CUR_PLAN_INDEX}"
    break
  fi
done

REPLAY_DIR="$SWE_DIR/runs/$RECORD_RUN_ID/replay"
REPLAY_MANIFEST="$REPLAY_DIR/manifest.json"
STATUS_JSON="$CHIEF_SAMPLE_DIR/pipeline_status_swe.json"

"$PYTHON_BIN" - "$STATUS_JSON" \
  "$INSTANCE_ID" "$RECORD_RUN_ID" "$MODEL" "$CHIEF_MODEL" \
  "$SUCCESS" "${SUCCESS_PLAN_INDEX:-}" "${SUCCESS_LLM_STEP:-}" \
  "${LAST_PLAN_INDEX:-}" "${LAST_LLM_STEP:-}" "${LAST_PAYLOAD_JSON:-}" \
  "$RECORD_DIR" "$REPLAY_DIR" "$RECORD_MANIFEST" "$REPLAY_MANIFEST" \
  "$CHIEF_RESULT_JSONL" "${CHIEF_RESULT_SUMMARY:-}" \
  "$MAP_JSON" "$MAP_JSONL" "$PAYLOAD_DIR" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    out_json,
    instance_id,
    run_id,
    model,
    chief_model,
    success_raw,
    success_plan_index,
    success_llm_step,
    last_plan_index,
    last_llm_step,
    last_payload_json,
    record_dir,
    replay_dir,
    record_manifest,
    replay_manifest,
    chief_result_jsonl,
    chief_result_summary,
    map_json,
    map_jsonl,
    payload_dir,
) = sys.argv[1:]

def _to_int(x):
    try:
        return int(x)
    except Exception:
        return None

success = str(success_raw).strip().lower() == "true"
status = {
    "pipeline_completed": True,
    "replay_success": success,
    "instance_id": instance_id,
    "run_id": run_id,
    "model": model,
    "chief_model": chief_model,
    "success_plan_index": _to_int(success_plan_index),
    "success_llm_step": _to_int(success_llm_step),
    "last_plan_index": _to_int(last_plan_index),
    "last_llm_step": _to_int(last_llm_step),
    "last_payload_json": last_payload_json or None,
    "record_dir": record_dir,
    "replay_dir": replay_dir,
    "record_manifest": record_manifest,
    "replay_manifest": replay_manifest,
    "chief_result_jsonl": chief_result_jsonl,
    "chief_result_summary": chief_result_summary or None,
    "mapping_json": map_json,
    "mapping_jsonl": map_jsonl,
    "payload_dir": payload_dir,
    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
}

out_path = Path(out_json)
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
PY

echo
echo "=== Done ==="
echo "Record dir         : $RECORD_DIR"
echo "Replay dir         : $REPLAY_DIR"
echo "CHIEF result jsonl : $CHIEF_RESULT_JSONL"
echo "Mapping json       : $MAP_JSON"
if [[ "$SUCCESS" == "true" ]]; then
  echo "Replay status      : SUCCESS"
  echo "Success plan index : $SUCCESS_PLAN_INDEX"
  echo "Success llm step   : $SUCCESS_LLM_STEP"
else
  echo "Replay status      : NOT SOLVED (all runnable plans tried)"
  echo "Last plan index    : ${LAST_PLAN_INDEX:-unknown}"
  echo "Last llm step      : ${LAST_LLM_STEP:-unknown}"
fi
echo "Pipeline status    : $STATUS_JSON"
