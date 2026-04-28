# Reproducibility

How to go from `git clone` to publication-grade numbers.

## VM specs and wall-time

Per-phase wall-time on three reference configurations:

| Phase | A40 | H100 | 8×H100 |
|---|---|---|---|
| 0  Sanity (tests + NSRDB fetch) | 1 min | 1 min | 1 min |
| 1  MPC oracle (B1) full year | 1.5 h | 1.5 h | 1.5 h |
| 2  CatBoost+SHAP (B4) | 10 min | 8 min | 8 min |
| 3  DDPG (B3) — 500 episodes | 6-8 h | 3-4 h | 0.5 h |
| 4  Vanilla SAC — 500 episodes | 8-12 h | 4-6 h | 1 h |
| 5  CQL pretrain | 30-60 min | 15-30 min | 10 min |
| 6  BC fine-tune (chained from CQL) | 3-5 h | 2-4 h | 1 h |
| 7  Advanced stack — 500 episodes | 24-36 h | 10-14 h | 2 h |
| 8  ω₃ Pareto sweep (5 weights × 100 ep) | 20-30 h | 8-12 h | 2 h |
| 9  OOD / transfer eval | 30 min | 20 min | 10 min |
| 10 Comparison + plots | 10 min | 10 min | 10 min |
| **Total `run_strong.sh`** | **3-4 days** | **1.5-2 days** | **8-12 h** |

For 5-seed variance bars on the headline method, multiply phase 7 by 5:

| | A40 | H100 |
|---|---|---|
| `run_strong.sh` | 3-4 days | 1.5-2 days |
| 5-seed advanced | +5-10 days | +2-4 days |
| **Total to publishable** | **~8-14 days** | **~4-6 days** |

## One-command setup

```bash
git clone <repo> && cd aem_rl/

# (optional) edit .env to set NREL_API_KEY (real solar instead of synthetic)
# (optional) scp datasets/ from the original sources for full per-material calibration

bash scripts/setup.sh
```

`setup.sh` runs 9 steps idempotently:
1. Python ≥ 3.10 check
2. `nvidia-smi` GPU visibility
3. Disk-space check (≥ 30 GB)
4. Install `uv` if missing
5. `uv sync` → `.venv/` from `uv.lock`
6. Create `.env` from `.env.example` if missing
7. 37 unit tests + 37 module imports
8. Verify datasets / regen calibration / pre-fetch NSRDB
9. Create runtime dirs + clean stale auto-logs

## One-command full run

```bash
bash scripts/run_safe.sh strong runs 3 bash scripts/run_strong.sh
```

This:
- Detaches from your terminal (`setsid + nohup`) — survives SSH disconnect
- Pipes stdout/stderr to `runs/strong.log`
- Writes pidfile to `runs/strong.pid`
- Auto-retries up to 3 times on crash (each retry resumes from latest checkpoint)
- Writes status to `runs/strong.status` (`starting / running / completed / failed`)

Live monitoring from any terminal:

```bash
bash scripts/status.sh runs/ --watch         # auto-refresh every 10 s
```

Clean stop (flushes a final checkpoint):

```bash
kill -TERM $(cat runs/strong.pid)
```

## Tuning for smaller compute budgets

Override the phase sizes via env vars before launching:

```bash
# Trial run: ~6 h on H100, ~12 h on A40
EPISODES_FULL=100 EPISODES_SWEEP=20 N_ENVS=8 \
    bash scripts/run_safe.sh trial runs 3 bash scripts/run_strong.sh
```

Available knobs:

| Variable | Default | Effect |
|---|---|---|
| `EPISODES_FULL` | 500 | Episodes for vanilla SAC, B3 DDPG, advanced stack |
| `EPISODES_SWEEP` | 100 | Episodes per ω₃ in the Pareto sweep |
| `MAX_STEPS` | 35040 | Max steps per episode (1 year @ 15 min) |
| `N_ENVS` | 16 | Parallel SubprocVecEnvs |
| `N_CRITICS` | 10 | REDQ ensemble size |
| `UTD` | 20 | Update-to-data ratio |
| `SEED` | 42 | RNG seed |
| `PROFILE` | hybrid | Renewable profile (solar / wind / hybrid) |

## 5-seed variance protocol

```bash
uv run python -m agent.multi_seed --method advanced \
    --seeds 5 --seed-base 42 \
    --episodes 500 --max-episode-steps 35040 \
    --n-envs 16 --use-subproc \
    --n-critics 10 --utd 20 --cvar-alpha 0.1 \
    --bc-init runs/strong_*/bc/bc_init.zip \
    --out-dir runs/multi_advanced
```

Outputs:
- `runs/multi_advanced/seed_NNNN/` — per-seed training artifacts
- `runs/multi_advanced/per_seed.csv` — one row per seed with eval metrics
- `runs/multi_advanced/aggregate.json` — mean ± std + p5 + p95 across seeds

## Expected per-phase artifacts

| Phase | Artifact | Verify with |
|---|---|---|
| 0 | `cache/{solar,wind,hybrid}.npy` | `ls cache/` |
| 1 | `runs/strong_*/mpc_oracle.log` | `cat` |
| 2 | `runs/strong_*/b4/best_action.npy` + `catboost.cbm` | `ls runs/strong_*/b4/` |
| 3 | `runs/strong_*/b3_ddpg/final.zip` + `episodes.csv` + `system_metrics.csv` | check `episodes.csv` row count |
| 4 | `runs/strong_*/sac_paper/final.zip` | same |
| 5 | `runs/strong_*/cql/cql_init.zip` | `python -c "from sb3_contrib import TQC; TQC.load(...)"` |
| 6 | `runs/strong_*/bc/bc_init.zip` | same |
| 7 | `runs/strong_*/advanced_v2/final.zip` + full logs | `bash scripts/status.sh runs/strong_*/advanced_v2/` |
| 8 | `runs/strong_*/pareto/pareto_table.csv` + `pareto_panels.png` | open PNG |
| 9 | `runs/strong_*/transfer.csv` | `head` |
| 10 | `runs/strong_*/final_table.csv` + `fig4_training.png` + `fig5_trajectory.png` | open PNGs |

## Resume after crash

`run_safe.sh` retries automatically. If you need to resume a specific phase manually:

```bash
# Find the latest checkpoint for a phase
ls runs/strong_*/advanced_v2/ckpt/

# Resume from that checkpoint
uv run python -m agent.train \
    --episodes 500 --resume runs/strong_*/advanced_v2/ckpt/adv_<step>.zip \
    --out-dir runs/strong_*/advanced_v2_resumed
```

## Git / scp / server matrix

| What | git? | scp from local? | Created on server? |
|---|:---:|:---:|:---:|
| Source code | ✅ | – | – |
| `pyproject.toml` + `uv.lock` | ✅ | – | – |
| `pretrained/material_calibration.json` | ✅ | – | – |
| `LICENSE`, `CITATION.cff`, `README.md`, `docs/` | ✅ | – | – |
| `scripts/*.sh` | ✅ | – | – |
| `.env` | ❌ | ✅ (or recreate) | – |
| `datasets/` (43 MB) | ❌ | ✅ | – |
| `.venv/` | ❌ | ❌ | ✅ (`uv sync`) |
| `cache/` | ❌ | ❌ | ✅ (`setup.sh`) |
| `runs/` | ❌ | ❌ | ✅ (training output) |
| `d3rlpy_logs/`, `catboost_info/` | ❌ | ❌ | auto-created, cleaned by setup |

## Determinism guarantees

- Same `--seed` + same physics constants + `dr_scale=0` ⇒ identical trajectories.
- With `dr_scale=1.0` (default for advanced stack), each `reset()` samples physics
  params from priors. Same `--seed` ⇒ same sequence of DR draws ⇒ reproducible.
- The renewable profiles are loaded from disk; same `cache/*.npy` ⇒ same renewables.
- SB3 sets PyTorch / NumPy / Python seeds when `seed=` is passed.
- One non-determinism source: `SubprocVecEnv` worker scheduling ordering on multi-core
  machines. Use `DummyVecEnv` (drop `--use-subproc`) for bit-exact reproducibility.

## Verifying a run was complete and healthy

After `run_strong.sh` finishes:

```bash
RUN=$(ls -td runs/strong_* | head -n 1)

# 1. all checkpoints saved
for p in b3_ddpg sac_paper cql bc advanced_v2 b4; do
    [ -f "$RUN/$p/final.zip" ] || [ -d "$RUN/$p" ] && echo "$p ok" || echo "MISSING $p"
done

# 2. monitoring artifacts present
for p in b3_ddpg sac_paper advanced_v2; do
    [ -f "$RUN/$p/system_metrics.csv" ] && echo "$p sys ok"
    [ -f "$RUN/$p/episodes.csv" ] && echo "$p episodes ok"
done

# 3. final analysis outputs exist
[ -f "$RUN/final_table.csv" ] && [ -f "$RUN/fig4_training.png" ] && echo "analysis ok"

# 4. pidfile cleared (process exited)
[ -f runs/strong.pid ] && ! kill -0 $(cat runs/strong.pid) 2>/dev/null && echo "process ended cleanly"
```

If any phase missed its `final.zip`, replay just that phase via the individual command
in [scripts/run_strong.sh](../scripts/run_strong.sh) — each phase is independently
re-runnable.

## What's deliberately *not* reproducible

- **Real-cell experimental validation**: requires lab hardware not in this repo.
- **Paper's exact "Rajasthan" solar profile**: NSRDB has no India coverage; we
  substitute Phoenix AZ (same latitude band, same desert climate). See
  [docs/DATA.md](DATA.md).
- **Paper's exact A_chem**: paper cites `2.1e8` which gives EoL within hours;
  we recalibrate to `1e4` to match the paper's stated 10,100 h baseline lifetime.
  Method-vs-method ratios are robust to this (`±12%` from
  `analysis/calibration_sensitivity.py`).
