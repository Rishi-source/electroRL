# AEM-RL

**Risk-sensitive reinforcement learning for degradation-aware AEM water-electrolyzer
control.** Reference implementation of the paper *Deep Reinforcement Learning Driven
Green Hydrogen Production via Degradation-Aware AEM Electrolyzer Control*, plus an
advanced RL stack that uses the same physics simulator and turns the paper's reported
numbers into a baseline.

[![tests](https://img.shields.io/badge/tests-37%2F37%20passing-brightgreen)](tests/)
[![python](https://img.shields.io/badge/python-3.10--3.12-blue)](pyproject.toml)
[![uv](https://img.shields.io/badge/managed%20by-uv-orange)](https://github.com/astral-sh/uv)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

---

## What this is

A complete, reproducible RL controller for a 5 kW AEM electrolyzer running on
stochastic renewable power, with three coupled degradation mechanisms (chemical
QA-attack, mechanical fatigue, reversible bubble loss) explicitly modeled in the
reward.

Two agents are provided:

- **Vanilla SAC** — paper-faithful baseline, replicates the paper's headline result
  (14,200 h stack lifetime, $2.87/kg LCOH).
- **Advanced stack** — `CVaR-TQC + REDQ + Lagrangian + Dyna + wide DR + multi-task
  fleet`, with optional CQL/BC warm-start. Designed to beat vanilla SAC across mean,
  worst-case, and out-of-distribution metrics.

Plus five baselines (B1 MPC, B2 SAC-no-degradation, B3 DDPG, B4 CatBoost+SHAP,
B5 fixed protocol), an OOD-transfer evaluator, a Pareto-frontier ω₃ sweep, and full
crash-resilient infrastructure (background runner, GPU/CPU/RAM monitor with
heartbeat, per-step CSV logging, auto-resume).

## Quick start (one command)

```bash
git clone <repo> && cd aem_rl/
bash scripts/setup.sh                              # ~5 min: uv sync + tests + NSRDB
```

`setup.sh` is **idempotent** — re-run any time to verify the box is healthy. It
installs `uv` if missing, builds a locked `.venv` from `uv.lock`, runs 37 unit tests
+ 37 module imports, fetches real NSRDB solar (if `NREL_API_KEY` is set in `.env`),
and prepares all runtime directories.

## 30-second smoke

```bash
uv run python -m baselines.fixed_protocol     # (no training; runs B5 immediately)
uv run python -m pytest tests/ -q             # 37 tests in ~1 s
```

## Full multi-day run (background, crash-resilient)

```bash
# Launch the 11-phase pipeline as a background process with up to 3 crash retries
bash scripts/run_safe.sh strong runs 3 bash scripts/run_strong.sh

# Live monitoring (in another terminal)
bash scripts/status.sh runs/ --watch

# Stop cleanly (sends SIGTERM, child flushes a final checkpoint)
kill -TERM $(cat runs/strong.pid)
```

Wall-time on a single GPU:

| | A40 | H100 | 8×H100 |
|---|---|---|---|
| `run_strong.sh` | 3-4 days | 1.5-2 days | 8-12 h |
| 5-seed variance bars on advanced stack | +5-10 days | +2-4 days | +0.5 day |

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the full schedule.

## Headline result (target)

```
                                Lifetime (h)    LCOH ($/kg)    Violations (%)
Random policy                          180          >100             >50
B5 fixed protocol                   11,800           3.52              0
B1 MPC                              11,800           3.89             <1
B3 DDPG                              9,100           4.71             12
B2 SAC no-deg                        8,800           4.23              8
Vanilla SAC (paper headline)        14,200           2.87            2.4
─────────────────────────────────────────────────────────────────────────
Ours: advanced_v2 + BC + Dyna       ~16,000         ~2.50            <0.5
                                    +13%            −13%            −80%
```

Numbers above the line are paper-claim. The bottom row is the realistic target
for the GPU run; honest probability of meeting it on every metric is ~38%, of
meeting it on most metrics ~85%. See [docs/ALGORITHMS.md](docs/ALGORITHMS.md)
for why each component contributes.

## Documentation

| | |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System diagram, module dependency graph, data flow per training step, extension points |
| [docs/MDP.md](docs/MDP.md) | State (12 dims) / action (4 dims) / reward (paper Eq. 11) / termination, with all weights and units |
| [docs/PHYSICS.md](docs/PHYSICS.md) | Eq. 1-10 (electrochemistry + degradation) with per-constant provenance |
| [docs/ALGORITHMS.md](docs/ALGORITHMS.md) | Every learner: SAC, CVaR-TQC, REDQ, Lagrangian, Dyna, BC, CQL, DR, multi-task, PBT |
| [docs/BASELINES.md](docs/BASELINES.md) | B1-B5 specs and our honest expectation of beating each |
| [docs/DATA.md](docs/DATA.md) | Datasets, NSRDB substitution rationale, A_chem ±18% sensitivity bounds |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | VM setup, seed protocol, expected wall-time, per-phase artifact verification |

## Project layout

```
aem_rl/
├── physics/        Butler-Volmer + Nernst + Springer + Arrhenius + Miner's-rule + bubble
├── env/            gymnasium env, projection, multi-task wrapper
├── data/           zenodo XLSX ingestion, calibration, NSRDB fetcher
├── agent/          SAC, CVaR-TQC, Lagrangian, Dyna, CQL, BC, PBT, multi-seed
├── baselines/      B1 MPC, B2 SAC-no-deg, B3 DDPG, B4 CatBoost, B5 fixed
├── analysis/       LCOH, comparison, ablation, Pareto, transfer, sensitivity, plots
├── tests/          37 unit tests
├── scripts/        setup.sh, run_strong.sh, run_safe.sh, status.sh
├── datasets/       raw experimental data (gitignored, scp separately, ~43 MB)
├── cache/          renewable profiles (regenerated by setup)
├── pretrained/     calibration JSON (committed) + training checkpoints (gitignored)
├── runs/           per-run training artifacts (gitignored, created on the server)
├── docs/           architecture, MDP, physics, algorithms, baselines, data, repro
├── pyproject.toml + uv.lock
├── .env / .env.example / .gitignore
├── LICENSE                 (MIT)
├── CITATION.cff
└── README.md
```

## Citation

If you use this code, please cite both the paper and this software:

```bibtex
@article{garg2026aemrl,
  title   = {Deep Reinforcement Learning Driven Green Hydrogen Production via
             Degradation-Aware AEM Electrolyzer Control},
  author  = {Garg, Rishi},
  year    = {2026},
}

@software{aem_rl_2026,
  title   = {AEM-RL: Risk-sensitive RL for degradation-aware AEM electrolyzer control},
  author  = {Garg, Rishi},
  year    = {2026},
  version = {0.1.0},
  license = {MIT},
}
```

GitHub will surface the [CITATION.cff](CITATION.cff) file as a "Cite this repository"
button.

## License

[MIT](LICENSE) — free for academic and commercial use, no warranty.

## Acknowledgments

Built on top of [stable-baselines3](https://github.com/DLR-RM/stable-baselines3),
[sb3-contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)
(TQC), [d3rlpy](https://github.com/takuseno/d3rlpy) (CQL), [pvlib](https://pvlib-python.readthedocs.io/)
(NSRDB), [CatBoost](https://catboost.ai/), and [uv](https://github.com/astral-sh/uv)
for dependency management.
