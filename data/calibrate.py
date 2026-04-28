"""Calibrate per-material degradation parameters from zenodo durability traces.

Honest scope: the zenodo files only record (time, voltage) at unknown
temperature/current. We cannot fit Arrhenius (A, Ea) absolutely. What we CAN
compute is each material's *relative* dV/dt slope, which we use as a per-task
multiplier on the paper-calibrated nominal A_chem.

The reference material is taken to be the one with the *lowest non-negative
mean slope* in the dataset (treated as our "Sustainion-equivalent" anchor).
All other materials' A_chem is scaled by slope/slope_ref.

Output:
    pretrained/material_calibration.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from data.ingest_zenodo import load_all_durability_traces, summarize


CACHE_PATH = Path(__file__).resolve().parents[1] / "pretrained" / "material_calibration.json"


def calibrate() -> Dict[str, dict]:
    """Fit per-material A_chem multipliers from the zenodo durability dV/dt slopes."""
    traces = load_all_durability_traces()
    summary = summarize(traces)
    if not summary:
        return {
            "_meta": {
                "status": "no_traces",
                "note": "No zenodo durability traces could be parsed; using paper defaults.",
            }
        }

    # Reference: smallest non-negative mean slope.
    pos_slopes = {
        m: s["dVdt_uV_per_h_mean"]
        for m, s in summary.items()
        if s["dVdt_uV_per_h_mean"] > 0
    }
    if not pos_slopes:
        # All slopes are negative (recovering) — use |min| as reference.
        ref_material = min(summary, key=lambda m: abs(summary[m]["dVdt_uV_per_h_mean"]))
    else:
        ref_material = min(pos_slopes, key=pos_slopes.get)
    ref_slope = max(abs(summary[ref_material]["dVdt_uV_per_h_mean"]), 1.0)  # uV/h, floor at 1

    out: Dict[str, dict] = {
        "_meta": {
            "status": "ok",
            "n_materials": len(summary),
            "ref_material": ref_material,
            "ref_slope_uV_per_h": float(ref_slope),
            "method": (
                "Zenodo files lack temperature metadata; absolute Arrhenius fit is "
                "impossible. We expose per-material slope ratios as multiplicative "
                "scalings on A_chem. The reference (anchor) is the slowest-aging "
                "material in the dataset, treated as Sustainion-nominal."
            ),
        }
    }
    for material, s in summary.items():
        slope = abs(s["dVdt_uV_per_h_mean"])
        out[material] = {
            "dVdt_uV_per_h": s["dVdt_uV_per_h_mean"],
            "dVdt_uV_per_h_std": s["dVdt_uV_per_h_std"],
            "n_replicates": s["n_replicates"],
            "v_start_mean_V": s["v_start_mean_V"],
            "A_chem_multiplier": float(max(slope / ref_slope, 0.05)),
        }
    return out


def save_calibration() -> Path:
    """Run `calibrate()` and persist the result to pretrained/material_calibration.json."""
    cal = calibrate()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(cal, f, indent=2)
    return CACHE_PATH


def load_calibration() -> Dict[str, dict]:
    """Load (and lazily generate) the per-material calibration dictionary."""
    if not CACHE_PATH.exists():
        save_calibration()
    with open(CACHE_PATH) as f:
        return json.load(f)


if __name__ == "__main__":
    path = save_calibration()
    print(f"Wrote calibration to {path}")
    cal = load_calibration()
    meta = cal.pop("_meta")
    print(f"\n{meta['method']}\n")
    print(f"Reference material: {meta['ref_material']}  ({meta['ref_slope_uV_per_h']:.1f} uV/h)")
    print(f"Per-material A_chem multipliers (relative to reference):")
    for m, s in sorted(cal.items(), key=lambda kv: kv[1]["A_chem_multiplier"]):
        print(f"  {m:45s}  x{s['A_chem_multiplier']:6.2f}   "
              f"slope={s['dVdt_uV_per_h']:+8.1f} uV/h")
