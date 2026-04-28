#!/usr/bin/env bash
# run_safe.sh — wrap any long-running command for crash-resilient execution.
#
# Features:
#   * Background process via setsid + nohup (survives SSH disconnect)
#   * stdout+stderr piped to a timestamped log
#   * pidfile written so you can kill -TERM "$(cat pidfile)" cleanly
#   * Auto-retry on crash (up to MAX_RETRIES times)
#   * Atomic 'status' file updated each retry: starting / running / completed / failed
#   * SIGTERM forwarded to the child so checkpoints get flushed
#
# Usage:
#   bash run_safe.sh <name> <log_dir> <max_retries> <command...>
# Example:
#   bash run_safe.sh adv_v2 runs/strong_$(date +%s) 3 \
#       python -m agent.train --episodes 500 --n-envs 16 --use-subproc \
#              --n-critics 10 --utd 20 --bc-init runs/bc/bc_init.zip \
#              --out-dir runs/strong_xxx/advanced_v2

set -uo pipefail

if [[ $# -lt 4 ]]; then
    echo "usage: bash $0 <name> <log_dir> <max_retries> <command...>" >&2
    exit 2
fi

NAME=$1; shift
LOG_DIR=$1; shift
MAX_RETRIES=$1; shift
CMD=("$@")

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/$NAME.log"
STATUS="$LOG_DIR/$NAME.status"
PIDFILE="$LOG_DIR/$NAME.pid"
EXITFILE="$LOG_DIR/$NAME.exitcode"

write_status() { echo "$1 $(date -u +%FT%TZ) $2" > "$STATUS.tmp" && mv "$STATUS.tmp" "$STATUS"; }

run_once() {
    local attempt=$1
    write_status "running" "attempt=$attempt cmd='${CMD[*]}'"
    echo "[$(date -u +%FT%TZ)] [$NAME] attempt $attempt: ${CMD[*]}" >> "$LOG"
    "${CMD[@]}" >> "$LOG" 2>&1 &
    local child=$!
    echo "$child" > "$PIDFILE"
    # forward SIGTERM/SIGINT to child for graceful shutdown
    trap "kill -TERM $child 2>/dev/null; wait $child; exit 130" INT TERM
    wait "$child"
    local rc=$?
    echo "$rc" > "$EXITFILE"
    return $rc
}

main() {
    write_status "starting" "max_retries=$MAX_RETRIES"
    for attempt in $(seq 1 "$MAX_RETRIES"); do
        if run_once "$attempt"; then
            write_status "completed" "attempt=$attempt"
            echo "[$(date -u +%FT%TZ)] [$NAME] DONE (attempt $attempt)" >> "$LOG"
            exit 0
        fi
        rc=$?
        echo "[$(date -u +%FT%TZ)] [$NAME] attempt $attempt failed rc=$rc" >> "$LOG"
        if [[ $attempt -lt $MAX_RETRIES ]]; then
            write_status "retrying" "attempt=$attempt rc=$rc"
            sleep 30
        fi
    done
    write_status "failed" "all $MAX_RETRIES attempts failed (last rc=$rc)"
    exit "$rc"
}

# Detach from controlling terminal so SSH disconnect doesn't kill us.
# Re-exec uses absolute path so it works regardless of cwd.
if [[ -z "${RUN_SAFE_DAEMONIZED:-}" ]]; then
    SCRIPT_PATH="${BASH_SOURCE[0]}"
    while [[ -L "$SCRIPT_PATH" ]]; do SCRIPT_PATH=$(readlink "$SCRIPT_PATH"); done
    SCRIPT_ABS=$(cd "$(dirname "$SCRIPT_PATH")" && pwd)/$(basename "$SCRIPT_PATH")
    STATUS_SH=$(cd "$(dirname "$SCRIPT_PATH")" && pwd)/status.sh
    export RUN_SAFE_DAEMONIZED=1
    setsid nohup bash "$SCRIPT_ABS" "$NAME" "$LOG_DIR" "$MAX_RETRIES" "${CMD[@]}" \
        </dev/null >/dev/null 2>&1 &
    sleep 0.5
    echo "[$NAME] started in background, log -> $LOG, status -> $STATUS, pid -> $PIDFILE"
    echo "  monitor with: bash $STATUS_SH $LOG_DIR"
    echo "  stop with   : kill -TERM \$(cat $PIDFILE)"
    exit 0
fi

main
