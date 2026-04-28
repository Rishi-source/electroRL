#!/usr/bin/env bash
# setup.sh — one-shot setup for a fresh GPU VM.
#
# Idempotent: safe to re-run. Detects what's already done and skips it.
#
# Usage:   bash scripts/setup.sh        (run from project root or anywhere)
# Exit 0 on success, non-zero on any required step failing.

set -euo pipefail

# ---------- helpers ----------
GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'; RESET=$'\033[0m'
ok()    { echo "${GREEN}[ok]${RESET}  $*"; }
warn()  { echo "${YELLOW}[warn]${RESET} $*"; }
err()   { echo "${RED}[err]${RESET}  $*" >&2; }
step()  { echo; echo "${GREEN}=====${RESET} $* ${GREEN}=====${RESET}"; }

# cd to PROJECT ROOT (parent of scripts/) — portable across Linux + macOS
SCRIPT_PATH="${BASH_SOURCE[0]}"
while [[ -L "$SCRIPT_PATH" ]]; do SCRIPT_PATH=$(readlink "$SCRIPT_PATH"); done
SCRIPT_DIR=$(cd "$(dirname "$SCRIPT_PATH")" && pwd)
cd "$SCRIPT_DIR/.."
PROJECT_ROOT=$(pwd)
echo "Project: $PROJECT_ROOT"
echo "Host   : $(hostname) ($(uname -s) $(uname -r))"
echo "User   : $(whoami)"

# ---------- 1. Python version ----------
step "1/9  Python version"
if ! command -v python3 >/dev/null; then
    err "python3 not found. Install Python 3.10-3.12 first (apt install python3.12)."
    exit 1
fi
PYV=$(python3 -c 'import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")')
ok "python3 = $PYV"
if [[ "$PYV" < "3.10" || "$PYV" > "3.12" ]]; then
    warn "Python $PYV is outside the tested range (3.10-3.12). Continuing but pin 3.12 if possible."
fi

# ---------- 2. NVIDIA GPU visibility ----------
step "2/9  GPU visibility"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
    ok "nvidia-smi present"
else
    warn "nvidia-smi NOT found. Training will run on CPU (~30x slower)."
    warn "On Ubuntu: sudo apt install nvidia-driver-535 nvidia-cuda-toolkit"
fi

# ---------- 3. Disk space (portable across Linux / macOS) ----------
step "3/9  Disk space"
# `df -Pk` is POSIX. Available is column 4 in 1K-blocks.
FREE_KB=$(df -Pk . | awk 'NR==2 {print $4}')
FREE_GB=$(( FREE_KB / 1024 / 1024 ))
if [[ $FREE_GB -lt 30 ]]; then
    err "Only ${FREE_GB} GB free in $PROJECT_ROOT. Need >= 30 GB for full run (checkpoints + replay buffers)."
    exit 1
fi
ok "${FREE_GB} GB free"

# ---------- 4. uv installer ----------
step "4/9  uv (package manager)"
if ! command -v uv >/dev/null; then
    echo "Installing uv via the official installer (curl)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Make uv visible in this shell
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    if ! command -v uv >/dev/null; then
        err "uv install completed but binary not on PATH. Re-source your shell rc and re-run."
        exit 1
    fi
fi
ok "uv $(uv --version | awk '{print $2}')"

# ---------- 5. Locked .venv via uv sync ----------
step "5/9  .venv via uv sync (this is the long step on first run)"
uv sync --frozen 2>/dev/null || uv sync
ok ".venv populated; lock file: $(wc -c < uv.lock | tr -d ' ') bytes"

# ---------- 6. .env (NREL key) ----------
step "6/9  .env file (NREL_API_KEY)"
if [[ -f .env ]]; then
    ok ".env present (auto-loaded by data.nsrdb_fetch)"
else
    if [[ -f .env.example ]]; then
        cp .env.example .env
        warn ".env created from .env.example — edit it and set NREL_API_KEY + NREL_EMAIL"
    else
        cat > .env <<'EOF'
# NREL NSRDB API — sign up free at https://developer.nrel.gov/signup/
NREL_API_KEY=YOUR_KEY_HERE
NREL_EMAIL=you@example.com
EOF
        warn ".env created with placeholder — edit and set NREL_API_KEY + NREL_EMAIL"
    fi
fi

# ---------- 7. Smoke test ----------
step "7/9  Smoke test (37 unit tests, ~2s)"
if uv run python -m pytest tests/ -q; then
    ok "all 37 tests pass"
else
    err "tests failed — DO NOT proceed to long runs until these pass"
    exit 1
fi

# Quick import sweep (catches any deferred-import issues)
uv run python -c "
import importlib, sys
sys.path.insert(0, '.')
mods = [
    'physics.constants','physics.electrochem','physics.degradation','physics.randomized',
    'env.aem_env','env.projection','env.safety_wrapper','env.multi_task','env.renewables',
    'data.ingest_zenodo','data.calibrate','data.nsrdb_fetch',
    'agent.lagrangian','agent.cvar_objective','agent.tqc_redq','agent.dyna_callback',
    'agent.train_sac','agent.train','agent.eval','agent.logging_utils',
    'agent.bc_warmstart','agent.pbt','agent.cql_pretrain','agent.multi_seed',
    'agent.system_monitor',
    'baselines.fixed_protocol','baselines.sac_no_deg','baselines.mpc_oracle',
    'baselines.ddpg_microgrid','baselines.catboost_static',
    'analysis.lcoh','analysis.compare','analysis.ablation','analysis.pareto',
    'analysis.transfer','analysis.plots','analysis.calibration_sensitivity',
]
errs = 0
for m in mods:
    try: importlib.import_module(m)
    except Exception as e: print(f'IMPERR {m}: {type(e).__name__}: {e}'); errs += 1
sys.exit(1 if errs else 0)
" && ok "all 37 modules import cleanly" || { err "import failures above"; exit 1; }

# ---------- 8. Cache + zenodo data + calibration ----------
step "8/9  Verify datasets + (re)generate calibration + pre-cache renewables"
if [[ -d "datasets/zenodo data" ]]; then
    ok "datasets/zenodo data/ present ($(du -sh 'datasets/zenodo data' | awk '{print $1}'))"
    # Refresh the calibration JSON from the present datasets
    uv run python -m data.calibrate >/dev/null 2>&1 \
        && ok "pretrained/material_calibration.json regenerated from datasets/zenodo data/"
elif [[ -f "pretrained/material_calibration.json" ]]; then
    ok "datasets/zenodo data/ absent — using committed pretrained/material_calibration.json"
else
    warn "datasets/zenodo data/ AND pretrained/material_calibration.json both missing —"
    warn "calibration will fall back to paper defaults at runtime"
fi
for d in "datasets/datadoi" "datasets/22353862"; do
    [[ -d "$d" ]] && ok "$d/ present" || warn "$d/ not found (optional auxiliary characterization)"
done

# Pre-fetch real solar (only if user provided a real key)
if grep -q "^NREL_API_KEY=YOUR_KEY_HERE" .env 2>/dev/null; then
    warn "skipping NSRDB pre-fetch (NREL_API_KEY is still the placeholder)"
    warn "edit .env, then re-run:  uv run python -m data.nsrdb_fetch --use-real"
else
    if uv run python -m data.nsrdb_fetch --use-real 2>/dev/null; then
        ok "NSRDB pre-fetch succeeded (cache/{solar,wind,hybrid}.npy)"
    else
        warn "NSRDB pre-fetch failed (network? bad key? India coordinates?) — falling back to synthetic"
        uv run python -m data.nsrdb_fetch
    fi
fi

# ---------- 9. Ensure all gitignored runtime dirs exist + clean stale logs ----------
step "9/9  Ensure runtime dirs exist + clean stale auto-logs"
# Create empty dirs that downstream scripts assume exist
for d in runs cache pretrained datasets; do
    [[ -d "$d" ]] || { mkdir -p "$d"; ok "created $d/"; }
done
# Clean stale auto-generated logs from previous runs (saves disk + avoids noise
# in monitoring). Safe: any active training will recreate them.
for d in d3rlpy_logs catboost_info; do
    if [[ -d "$d" ]]; then
        sz=$(du -sh "$d" 2>/dev/null | awk '{print $1}')
        rm -rf "$d"
        ok "cleaned stale $d/ (${sz})"
    fi
done
# Final summary of what's in place
echo
echo "  ${GREEN}runtime dirs:${RESET}"
for d in .venv runs cache pretrained datasets; do
    if [[ -d "$d" ]]; then
        n=$(ls -1 "$d" 2>/dev/null | wc -l | tr -d ' ')
        sz=$(du -sh "$d" 2>/dev/null | awk '{print $1}')
        echo "    $d/  ($n entries, $sz)"
    fi
done

# ---------- Summary ----------
echo
echo "${GREEN}════════════════════════════════════════════════════════════════${RESET}"
echo "  Setup complete on $(hostname)"
echo "${GREEN}════════════════════════════════════════════════════════════════${RESET}"
echo
echo "Next steps (in this order):"
echo
echo "  ${GREEN}# 1. Trial run (~6h on H100, ~12h on A40) to surface VM-specific bugs${RESET}"
echo "  EPISODES_FULL=100 EPISODES_SWEEP=20 N_ENVS=16 \\"
echo "      bash scripts/run_safe.sh trial runs 3 bash scripts/run_strong.sh"
echo
echo "  ${GREEN}# 2. Live monitoring (in another terminal)${RESET}"
echo "  bash scripts/status.sh runs/ --watch"
echo
echo "  ${GREEN}# 3. Full run (~3-4 days A40, ~1.5-2 days H100)${RESET}"
echo "  bash scripts/run_safe.sh strong runs 3 bash scripts/run_strong.sh"
echo
echo "  ${GREEN}# 4. Multi-seed for variance bars (~5 days A40, ~2 days H100)${RESET}"
echo "  uv run python -m agent.multi_seed --method advanced --seeds 5 \\"
echo "      --episodes 500 --n-envs 16 --use-subproc \\"
echo "      --bc-init runs/strong_*/bc/bc_init.zip --out-dir runs/multi_advanced"
echo
echo "  ${GREEN}# 5. Stop cleanly${RESET}"
echo "  kill -TERM \$(cat runs/strong.pid)"
echo
