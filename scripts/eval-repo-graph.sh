#!/usr/bin/env bash
# A/B: ENABLE_REPO_GRAPH off vs on.  Usage: [MODEL=... SEEDS="1 2 3"] scripts/eval-repo-graph.sh [make-target]
set -euo pipefail

TARGET="${1:-benchmark-2hop}"
read -r -a SEEDS <<< "${SEEDS:-1 2 3 4 5}"
export LLM_TIMEOUT="${LLM_TIMEOUT:-600}"

pytest_path="$(command -v pytest || true)"
if [[ "$pytest_path" != */.venv/bin/pytest ]]; then
  echo "ERROR: pytest resolves to '${pytest_path:-nothing}', not the project .venv. Activate it first." >&2
  exit 1
fi

COMMIT="$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- || echo '+dirty')"
LOG_DIR="/home/mathe/benchlogs/ab_${TARGET}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
echo "Commit: $COMMIT | target: $TARGET | MODEL=${MODEL:-<Makefile default>} | LLM_TIMEOUT=$LLM_TIMEOUT"
echo "Logging raw run outputs to: $LOG_DIR"
printf "\n%-16s | %-6s | %-8s | %-10s | %-8s\n" "Mode" "Seed" "Status" "Model" "Duration"
printf -- "-----------------+--------+----------+------------+---------\n"

for graph_flag in 0 1; do
  mode_label="REPO_GRAPH=${graph_flag}"
  pass_count=0; valid_count=0; invalid_count=0

  for seed in "${SEEDS[@]}"; do
    log_file="${LOG_DIR}/graph${graph_flag}_seed${seed}.log"
    start_ts=$(date +%s)

    rc=0
    ENABLE_REPO_GRAPH="$graph_flag" SEED="$seed" timeout "${RUN_TIMEOUT:-900}" make "$TARGET" ${MODEL:+MODEL="$MODEL"} >"$log_file" 2>&1 || rc=$?
    if [[ $rc -eq 0 ]]; then
      status="PASS"
      if [[ "$TARGET" == "benchmark-2hop" && -f scripts/oracle_2hop.py ]]; then
        if ! python scripts/oracle_2hop.py /tmp/benchmark_2hop >"${log_file%.log}.oracle" 2>&1; then
          status="OVERFIT"
        fi
      fi
      valid_count=$((valid_count + 1))
      if [[ "$status" == "PASS" ]]; then pass_count=$((pass_count + 1)); fi
    elif [[ $rc -eq 124 ]]; then
      status="INVALID"; invalid_count=$((invalid_count + 1))
    elif grep -qE "timed out|Error 127|Traceback|Baseline.*(fail|assert)" "$log_file" && ! grep -q "Turn 1/" "$log_file"; then
      status="INVALID"; invalid_count=$((invalid_count + 1))
    elif grep -qE "timed out|Ollama failed" "$log_file"; then
      status="INVALID"; invalid_count=$((invalid_count + 1))
    else
      if grep -q "preflight failed" "$log_file"; then
        status="INVALID"; invalid_count=$((invalid_count + 1))
      else
        status="FAIL"; valid_count=$((valid_count + 1))
      fi
    fi

    end_ts=$(date +%s)
    model=$(grep -Eo 'Model [^ ]+ is ready' "$log_file" | head -1 | awk '{print $2}' || true)
    printf "%-16s | %-6s | %-8s | %-10s | %-8s\n" "$mode_label" "$seed" "$status" "${model:--}" "$((end_ts - start_ts))s"
  done

  printf -- "-----------------+--------+----------+------------+---------\n"
  printf "%-16s | Summary: %d/%d valid runs passed (%d invalid)\n" "$mode_label" "$pass_count" "$valid_count" "$invalid_count"
  printf -- "-----------------+--------+----------+------------+---------\n"
done
