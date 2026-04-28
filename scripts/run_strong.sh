#!/usr/bin/env bash
# End-to-end "strong results" pipeline. Run on the GPU VM.
#
# Total wall-time on a single A100/H100: ~2-3 days (or 18-30h on 8 GPUs).
# Set EPISODES_FULL=100 EPISODES_SWEEP=20 N_ENVS=8 for a ~6h trial run.
#
# Each phase is launched via `uv run` so the locked .venv is used everywhere.
# Each phase emits: config.json, episodes.csv, system_metrics.csv, heartbeat.txt,
# status.txt, tensorboard logs, checkpoints.  Use `bash status.sh runs/strong_*`
# at any time for a live snapshot.

set -euo pipefail

# cd to PROJECT ROOT (parent of scripts/) — runnable from anywhere
SCRIPT_PATH="${BASH_SOURCE[0]}"
while [[ -L "$SCRIPT_PATH" ]]; do SCRIPT_PATH=$(readlink "$SCRIPT_PATH"); done
SCRIPT_DIR=$(cd "$(dirname "$SCRIPT_PATH")" && pwd)
cd "$SCRIPT_DIR/.."

ROOT=${ROOT:-runs/strong_$(date +%Y%m%d_%H%M%S)}
EPISODES_FULL=${EPISODES_FULL:-500}
EPISODES_SWEEP=${EPISODES_SWEEP:-100}
MAX_STEPS=${MAX_STEPS:-35040}
N_ENVS=${N_ENVS:-16}
N_CRITICS=${N_CRITICS:-10}
UTD=${UTD:-20}
SEED=${SEED:-42}
PROFILE=${PROFILE:-hybrid}

mkdir -p "$ROOT"
echo "Outputs : $ROOT"
echo "Monitor : bash scripts/status.sh $ROOT --watch"

UV="uv run"

# ----- 0. Sanity: tests + real solar fetch ----------------------------------
echo "[0/10] running unit tests + fetching real NSRDB solar (uses .env)"
$UV python -m pytest tests/ -q
$UV python -m data.nsrdb_fetch --use-real || echo "(NSRDB fetch failed; using synthetic)"

# ----- 1. MPC oracle (B1) ---------------------------------------------------
echo "[1/10] MPC oracle (B1) — single-shot evaluation"
$UV python -m baselines.mpc_oracle \
  --task-id 0 --profile $PROFILE --max-steps $MAX_STEPS \
  --n-samples 512 --horizon 192 --commit 24 --seed $SEED \
  | tee "$ROOT/mpc_oracle.log"

# ----- 2. CatBoost+SHAP static optimum (B4) --------------------------------
echo "[2/10] B4 CatBoost+SHAP static optimum"
$UV python -m baselines.catboost_static \
  --rollout-steps 50000 --seed $SEED --out "$ROOT/b4"

# ----- 3. DDPG microgrid (B3) ----------------------------------------------
echo "[3/10] B3 DDPG microgrid (degradation-blind)"
$UV python -m baselines.ddpg_microgrid \
  --episodes $EPISODES_FULL --n-envs $N_ENVS --use-subproc \
  --max-episode-steps $MAX_STEPS --seed $SEED \
  --out-dir "$ROOT/b3_ddpg"

# ----- 4. Vanilla SAC (paper baseline) -------------------------------------
echo "[4/10] Vanilla SAC paper baseline, $EPISODES_FULL episodes"
$UV python -m agent.train_sac \
  --episodes $EPISODES_FULL --n-envs $N_ENVS --use-subproc \
  --max-episode-steps $MAX_STEPS --seed $SEED \
  --policy-arch 256 256 \
  --log-trajectory --trajectory-every 4 \
  --out-dir "$ROOT/sac_paper"

# ----- 5. CQL offline pretraining (Phase E0) -------------------------------
echo "[5/10] CQL offline pretraining via d3rlpy"
$UV python -m agent.cql_pretrain \
  --episodes 30 --max-episode-steps $MAX_STEPS \
  --cql-steps 50000 --alpha-cql 5.0 --multitask-obs \
  --include-mpc --seed $SEED --n-critics $N_CRITICS \
  --out "$ROOT/cql"

# ----- 6. BC fine-tune of CQL actor on MPC trajectories --------------------
# Chains CQL (offline RL) -> BC (supervised actor alignment to MPC).
# The CQL model in Phase 5 learned Q + policy from offline data; BC then
# nudges its actor toward MPC-style trajectories. Final ckpt has both.
echo "[6/10] BC fine-tune (starting from CQL checkpoint) on 30 MPC trajectories"
$UV python -m agent.bc_warmstart \
  --teacher mpc --algo tqc --profile $PROFILE \
  --episodes 30 --max-episode-steps $MAX_STEPS \
  --bc-steps 20000 --multitask-obs \
  --mpc-samples 256 --mpc-horizon 192 --mpc-commit 24 \
  --start-from "$ROOT/cql/cql_init.zip" \
  --out "$ROOT/bc"

# ----- 7. Advanced stack with BC + Dyna + larger nets ----------------------
echo "[7/10] Advanced stack v2 (TQC+CVaR+Lagrangian+REDQ+Dyna+DR+multitask)"
$UV python -m agent.train \
  --episodes $EPISODES_FULL --n-envs $N_ENVS --use-subproc \
  --max-episode-steps $MAX_STEPS --seed $SEED \
  --n-critics $N_CRITICS --utd $UTD --cvar-alpha 0.1 \
  --policy-arch 512 512 256 \
  --bc-init "$ROOT/bc/bc_init.zip" \
  --dyna-every 1000 --dyna-branches 4 --dyna-horizon 8 \
  --log-trajectory --trajectory-every 4 \
  --out-dir "$ROOT/advanced_v2"

# ----- 8. omega3 sweep (Pareto frontier) -----------------------------------
echo "[8/10] omega3 Pareto sweep (5 weights x $EPISODES_SWEEP eps)"
$UV python -m analysis.pareto \
  --algo advanced --omegas 1.0 2.5 5.0 10.0 20.0 \
  --episodes $EPISODES_SWEEP --max-episode-steps $MAX_STEPS \
  --n-envs $N_ENVS --use-subproc \
  --n-critics $N_CRITICS --utd $UTD --cvar-alpha 0.1 \
  --eval-episodes-per-cell 3 --include-b5 \
  --seed $SEED --out-dir "$ROOT/pareto"

# ----- 9. OOD / transfer evaluation ----------------------------------------
echo "[9/10] OOD evaluation of advanced policy"
$UV python -m analysis.transfer \
  --policy "$ROOT/advanced_v2/final.zip" \
  --episodes-per-cell 5 \
  --max-episode-steps $MAX_STEPS \
  --include-b5 --ood-dr-scale 2.0 \
  --out-csv "$ROOT/transfer.csv"

# ----- 10. Final comparison + plots ----------------------------------------
echo "[10/10] Comparison table + plots"
$UV python -m analysis.compare \
  --b5 \
  --sac "$ROOT/sac_paper/final.zip" \
  --tqc "$ROOT/advanced_v2/final.zip" \
  --episodes-per-cell 5 --profiles solar wind hybrid \
  --out-csv "$ROOT/final_table.csv"
$UV python -m analysis.plots \
  --rundirs "$ROOT/sac_paper/SAC_1" "$ROOT/advanced_v2/TQC_1" \
  --labels "Vanilla SAC (paper)" "Advanced TQC (ours)" \
  --policy "$ROOT/advanced_v2/final.zip" \
  --out-fig4 "$ROOT/fig4_training.png" \
  --out-fig5 "$ROOT/fig5_trajectory.png"

echo
echo "════════════════════════════════════════════════════════════════"
echo "  Strong-run complete: $ROOT"
echo "════════════════════════════════════════════════════════════════"
echo "  final_table.csv             — head-to-head comparison"
echo "  pareto/pareto_table.csv     — omega3 sweep"
echo "  transfer.csv                — OOD generalization"
echo "  fig4_training.png           — training curves"
echo "  fig5_trajectory.png         — 48-h policy trace"
echo "  pareto/pareto_panels.png    — Pareto frontier plots"
echo "  b3_ddpg/, b4/, sac_paper/, advanced_v2/  — per-method artifacts (each has system_metrics.csv + status.txt)"
echo "════════════════════════════════════════════════════════════════"
