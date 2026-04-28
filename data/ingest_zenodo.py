"""Parse zenodo XLSX durability files into per-material (time, voltage) traces.

Each file contains 2-3 replicates as paired (time/h, Ewe/V) columns across three
sheets ('CP-BOT', '20-h durability', 'CP-EOT'). We pull only the durability sheet
since that's where the slow chemical-degradation slope is observable.

Usage:
    from data.ingest_zenodo import load_all_durability_traces
    traces = load_all_durability_traces()
    # traces: dict[material] -> list[(t_h, V) np.ndarray pairs]
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import openpyxl


ZENODO_DIR = Path(__file__).resolve().parents[1] / "datasets" / "zenodo data"
DURABILITY_SHEET_PATTERNS = ("durability", "durab")


def _material_from_filename(fname: str) -> str:
    """Extract a clean material tag from filenames like 'Fig. 2 Co3O4-additives-ionomer.xlsx'."""
    m = re.match(r"Fig\.\s*\d+\s*(.+?)\.xlsx", fname)
    if not m:
        return fname.replace(".xlsx", "")
    raw = m.group(1)
    raw = raw.replace("longterm durability", "").replace("longterm-durability", "").strip(" -")
    return raw


def _find_durability_sheet(wb: openpyxl.Workbook) -> str | None:
    for sh in wb.sheetnames:
        if any(pat in sh.lower() for pat in DURABILITY_SHEET_PATTERNS):
            return sh
    return None


def _extract_paired_traces(ws) -> List[Tuple[np.ndarray, np.ndarray]]:
    """A durability sheet has columns laid out as (time/h, Ewe/V) repeated 1..N times.
    Returns list of (t_array, V_array) per replicate. Empty cells in either column
    truncate the trace.
    """
    rows = list(ws.iter_rows(values_only=True))
    if len(rows) < 3:
        return []
    # Find header row containing 'time/h'
    header_row_idx = None
    for i, row in enumerate(rows[:5]):
        if any((c is not None) and ("time/h" in str(c).lower()) for c in row):
            header_row_idx = i
            break
    if header_row_idx is None:
        return []
    headers = rows[header_row_idx]
    n_cols = len(headers)
    traces = []
    for col0 in range(0, n_cols - 1, 2):
        h_t = str(headers[col0] or "").lower()
        h_v = str(headers[col0 + 1] or "").lower()
        if "time" not in h_t or "ewe" not in h_v:
            continue
        ts: List[float] = []
        vs: List[float] = []
        for r in rows[header_row_idx + 1:]:
            t = r[col0] if col0 < len(r) else None
            v = r[col0 + 1] if col0 + 1 < len(r) else None
            if t is None or v is None:
                continue
            try:
                ts.append(float(t))
                vs.append(float(v))
            except (TypeError, ValueError):
                continue
        if len(ts) < 50:
            continue
        traces.append((np.asarray(ts), np.asarray(vs)))
    return traces


def load_all_durability_traces() -> Dict[str, List[Tuple[np.ndarray, np.ndarray]]]:
    """Load all durability traces grouped by material."""
    out: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    if not ZENODO_DIR.is_dir():
        return out
    for fname in sorted(os.listdir(ZENODO_DIR)):
        if not fname.lower().endswith(".xlsx"):
            continue
        if not fname.startswith("Fig. 2"):
            continue
        path = ZENODO_DIR / fname
        try:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        except Exception as e:
            print(f"[ingest_zenodo] could not open {fname}: {e}")
            continue
        sheet = _find_durability_sheet(wb)
        if sheet is None:
            wb.close()
            continue
        traces = _extract_paired_traces(wb[sheet])
        wb.close()
        if not traces:
            continue
        material = _material_from_filename(fname)
        out.setdefault(material, []).extend(traces)
    return out


def linear_dV_dt_slope(t_h: np.ndarray, V: np.ndarray, drop_frac: float = 0.05) -> float:
    """Fit slope of V vs t over the central stable region (drop first/last drop_frac).
    Returns slope in V/h."""
    n = len(t_h)
    if n < 100:
        return float("nan")
    lo = int(n * drop_frac)
    hi = n - lo
    t_seg, V_seg = t_h[lo:hi], V[lo:hi]
    # Robust slope via polyfit (least squares)
    coeffs = np.polyfit(t_seg, V_seg, 1)
    return float(coeffs[0])  # V/h


def summarize(traces: Dict[str, List[Tuple[np.ndarray, np.ndarray]]]) -> Dict[str, dict]:
    """For each material, compute mean (and std) dV/dt slope and trace duration."""
    summary: Dict[str, dict] = {}
    for material, runs in traces.items():
        slopes: List[float] = []
        durations: List[float] = []
        v_starts: List[float] = []
        for (t, V) in runs:
            slope = linear_dV_dt_slope(t, V)
            if np.isfinite(slope):
                slopes.append(slope)
                durations.append(float(t[-1] - t[0]))
                v_starts.append(float(V[: max(1, len(V) // 50)].mean()))
        if not slopes:
            continue
        summary[material] = {
            "n_replicates": len(slopes),
            "dVdt_uV_per_h_mean": np.mean(slopes) * 1e6,
            "dVdt_uV_per_h_std": np.std(slopes) * 1e6,
            "duration_h_mean": float(np.mean(durations)),
            "v_start_mean_V": float(np.mean(v_starts)),
        }
    return summary


if __name__ == "__main__":
    traces = load_all_durability_traces()
    summary = summarize(traces)
    print(f"Loaded durability traces for {len(traces)} materials\n")
    for mat, s in sorted(summary.items()):
        print(f"  {mat:45s}  n={s['n_replicates']}  "
              f"dV/dt={s['dVdt_uV_per_h_mean']:+8.1f} uV/h "
              f"(std {s['dVdt_uV_per_h_std']:.1f})  "
              f"V_BoT={s['v_start_mean_V']:.3f}V  "
              f"dur~{s['duration_h_mean']:.1f}h")
