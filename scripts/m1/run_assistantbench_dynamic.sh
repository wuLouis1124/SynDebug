#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

export GAIA_ROOT="${GAIA_ROOT:-$REPO_ROOT/datasets/assistantbench_gaia_compat}"
export LEVELS="${LEVELS:-0}"
export M1_GAIA_LOG_ROOT="${M1_GAIA_LOG_ROOT:-$REPO_ROOT/logs/assistantbench}"

exec bash "$REPO_ROOT/scripts/run_all_gaia_dynamic.sh" "$@"
