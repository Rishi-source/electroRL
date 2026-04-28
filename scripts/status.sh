#!/usr/bin/env bash
# status.sh — print a live snapshot of all training runs in a given root.
#
# Usage:
#   bash status.sh                    # uses ./runs/
#   bash status.sh runs/strong_xxx    # specific root
#   bash status.sh --watch            # auto-refresh every 10s
#
# Reports per run-dir:
#   * status (from run_safe.sh)        — starting/running/completed/failed
#   * heartbeat age (from system_monitor) — alerts if >5 min stale
#   * latest GPU/CPU/memory snapshot     — from system_metrics.csv
#   * episode progress                   — from episodes.csv
#   * log tail                            — last 5 lines

set -uo pipefail

WATCH=0
ROOT=""
for a in "$@"; do
    case "$a" in
        --watch) WATCH=1 ;;
        *)       ROOT=$a ;;
    esac
done
ROOT=${ROOT:-runs}
[[ -d $ROOT ]] || { echo "no such dir: $ROOT" >&2; exit 1; }

print_one() {
    local d=$1
    local name=$(basename "$d")
    local status_file="$d/status.txt"
    local hb="$d/heartbeat.txt"
    local epcsv="$d/episodes.csv"
    local sysmcsv="$d/system_metrics.csv"

    echo "============================================================"
    echo "  $name"
    echo "============================================================"
    if [[ -f $status_file ]]; then
        cat "$status_file"
    else
        echo "  (no status.txt yet)"
    fi

    if [[ -f $hb ]]; then
        local hb_t=$(awk '{print $1}' "$hb" | tr -d '[:space:]')
        local now=$(date +%s)
        local age=$((now - hb_t))
        if (( age > 300 )); then
            echo "  ⚠ HEARTBEAT STALE: ${age}s ago"
        else
            echo "  heartbeat ok: ${age}s ago"
        fi
    fi

    if [[ -f $epcsv ]]; then
        local n_eps
        n_eps=$(wc -l < "$epcsv" | tr -d ' ')
        n_eps=$((n_eps - 1))   # subtract header
        echo "  episodes logged: $n_eps"
        if (( n_eps > 0 )); then
            local last=$(tail -n 1 "$epcsv")
            echo "    latest row : $last" | head -c 200; echo "..."
        fi
    fi

    if [[ -f $sysmcsv ]]; then
        echo "  latest system sample:"
        tail -n 1 "$sysmcsv" | tr ',' '\n' | nl | sed 's/^/    /'
    fi

    # Find run_safe log file if present
    for log in "$d"/*.log; do
        if [[ -f $log ]]; then
            echo "  log tail ($(basename "$log")):"
            tail -n 5 "$log" | sed 's/^/    /'
        fi
    done
}

scan_once() {
    clear 2>/dev/null || true
    echo "AEM-RL run status @ $(date -u +%FT%TZ)"
    echo "root: $ROOT"
    echo
    local found=0
    while IFS= read -r d; do
        [[ -d $d ]] || continue
        # Heuristic: directories that have either status.txt or episodes.csv
        if [[ -f "$d/status.txt" || -f "$d/episodes.csv" || -f "$d/heartbeat.txt" ]]; then
            print_one "$d"
            found=$((found + 1))
        fi
    done < <(find "$ROOT" -mindepth 1 -maxdepth 3 -type d 2>/dev/null | sort)
    if [[ $found -eq 0 ]]; then
        echo "(no active or completed runs found under $ROOT)"
    fi
}

if [[ $WATCH -eq 1 ]]; then
    while true; do scan_once; sleep 10; done
else
    scan_once
fi
