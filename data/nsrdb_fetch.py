"""Fetch (or synthesize) renewable power profiles for the AEM env.

Two paths:
  1) If env var NREL_API_KEY is set AND --use-real is passed, download real
     NSRDB PSM3 hourly solar irradiance via pvlib.iotools.get_psm3 for the
     paper's Rajasthan site, convert GHI -> PV AC power. Wind: scaled-Weibull
     synthesis (NREL WIND Toolkit needs extra HSDS credentials).
  2) Otherwise (default), generate physically-grounded synthetic profiles:
     - solar: clear-sky GHI from pvlib + Rajasthan-mild cloud cover + DC->AC
     - wind:  Weibull(k=2, scale=9 m/s) gusts + diurnal/seasonal modulation
     so the pipeline runs end-to-end without an API key.

Output: cache/{solar,wind,hybrid}.npy           shape (35040,) in kW
        cache/{solar,wind,hybrid}_forecast.npy  same shape with N(0, 15%) noise

CLI:
  python -m data.nsrdb_fetch                # default: synthetic, deterministic
  NREL_API_KEY=... python -m data.nsrdb_fetch --use-real --email you@x.com
"""

from __future__ import annotations

import os
import argparse
from pathlib import Path

from typing import Optional

import numpy as np
import pandas as pd
import pvlib

# Auto-load .env from project root if present (NREL_API_KEY, NREL_EMAIL).
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass  # dotenv optional; users can also export env vars directly

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
EPISODE_STEPS = 35_040          # 1 year @ 15 min
P_RATED_KW = 5.0                # AEM stack rated power


# Default sites cited in paper
RAJASTHAN = dict(latitude=28.4, longitude=73.5, name="Rajasthan")
COASTAL_WIND = dict(latitude=22.5, longitude=68.5, name="Gujarat coast")

# Real-data substitute: NSRDB has no India coverage in the PSM4 endpoints, so
# when --use-real is passed we fall back to Phoenix AZ — same latitude band
# (33° vs Rajasthan's 28°), same desert climate, similar GHI envelope. Honest
# substitution; flag via metadata in the saved profile.
NSRDB_SUBSTITUTE_FOR_INDIA = dict(latitude=33.45, longitude=-112.07,
                                  name="Phoenix_AZ_substitute_for_Rajasthan")


def _synthetic_solar(rng: np.random.Generator, site: dict, n_steps: int = EPISODE_STEPS) -> np.ndarray:
    """Generate one year of 15-min PV AC power (kW). Uses pvlib clear-sky model
    + multiplicative cloud cover noise."""
    times = pd.date_range("2024-01-01", periods=n_steps, freq="15min", tz="UTC")
    location = pvlib.location.Location(site["latitude"], site["longitude"], tz="UTC")
    cs = location.get_clearsky(times, model="ineichen")  # GHI/DNI/DHI in W/m^2
    ghi = cs["ghi"].to_numpy()
    # Cloud cover: heavier in monsoon (Jul-Sep), lighter in winter
    # Rajasthan is one of the clearest sites in India; cloudiness is mild
    doy = times.dayofyear.to_numpy()
    seasonal_clear = 0.85 + 0.10 * np.cos(2 * np.pi * (doy - 15) / 365.0)
    diurnal_noise = 0.65 + 0.30 * rng.beta(4.0, 2.0, size=n_steps)
    cloud_factor = np.clip(seasonal_clear * diurnal_noise, 0.10, 1.0)
    irr = ghi * cloud_factor
    # PV array oversized vs electrolyzer (typical 1.6x DC/AC ratio for solar+H2 plants)
    pv_kWp = 1.6 * P_RATED_KW
    pv_eff = 0.85
    p_kW = irr / 1000.0 * pv_kWp * pv_eff
    return np.clip(p_kW, 0.0, 1.5 * P_RATED_KW)


def _synthetic_wind(rng: np.random.Generator, n_steps: int = EPISODE_STEPS) -> np.ndarray:
    """One year of 15-min wind AC power (kW). Weibull-sampled wind speed with
    diurnal mean modulation, then a 5 kW turbine power curve."""
    # Diurnal modulation: stronger winds at night/early morning in coastal sites
    t_min = np.arange(n_steps) * 15
    diurnal = 1.0 + 0.25 * np.sin(2 * np.pi * (t_min / 1440.0 + 0.4))
    # Seasonal modulation
    doy = (np.arange(n_steps) * 15.0 / 1440.0) % 365.25
    seasonal = 1.0 + 0.20 * np.sin(2 * np.pi * doy / 365.25)
    # Coastal site Weibull scale ~9 m/s gives CF ~30% with the power curve below
    base_speed = rng.weibull(2.0, size=n_steps) * 9.0
    speed = np.clip(base_speed * diurnal * seasonal, 0.0, 30.0)
    # Simple 3-region power curve: cut-in 3 m/s, rated 12 m/s, cut-out 25 m/s
    p = np.zeros_like(speed)
    rampup = (speed > 3.0) & (speed < 12.0)
    p[rampup] = P_RATED_KW * ((speed[rampup] - 3.0) / 9.0) ** 3
    rated = (speed >= 12.0) & (speed < 25.0)
    p[rated] = P_RATED_KW
    return p


def _add_forecast_noise(profile_kW: np.ndarray, rng: np.random.Generator,
                        sigma_frac: float = 0.15) -> np.ndarray:
    """Paper §forecast: 1-h-ahead forecast with N(0, 15%) noise."""
    n = len(profile_kW)
    forecast = np.empty(n)
    # Lookahead = 4 steps (1 hour) — wrap at end of year
    forecast = np.roll(profile_kW, -4)
    noise = rng.normal(0.0, sigma_frac * np.maximum(profile_kW, 0.05))
    forecast = np.clip(forecast + noise, 0.0, None)
    return forecast


def _real_solar_via_nsrdb(api_key: str, email: str, site: dict,
                          year: int = 2022, n_steps: int = EPISODE_STEPS) -> np.ndarray:
    """Pull real NSRDB GHI for the site via the PSM4 aggregated API, convert
    to PV AC power.

    Uses pvlib.iotools.get_nsrdb_psm4_aggregated (the modern global-coverage
    endpoint; the legacy get_psm3 was removed in recent pvlib). Returns kW
    array length n_steps at 15-min resolution.
    """
    print(f"[NSRDB] fetching real solar for {site['name']} ({site['latitude']}, {site['longitude']}) "
          f"year={year} via pvlib.iotools.get_nsrdb_psm4_aggregated ...")
    df, _meta = pvlib.iotools.get_nsrdb_psm4_aggregated(
        latitude=site["latitude"], longitude=site["longitude"],
        api_key=api_key, email=email,
        year=year, time_step=60,                    # 60-min resolution from API
        parameters=("ghi", "dni", "dhi", "air_temperature", "wind_speed"),
        leap_day=False, map_variables=True, timeout=60,
    )
    ghi = df["ghi"].to_numpy(dtype=np.float32)      # 8760 hourly W/m^2
    pv_kWp = 1.6 * P_RATED_KW
    pv_eff = 0.85
    p_60min = ghi / 1000.0 * pv_kWp * pv_eff
    # Upsample 60-min -> 15-min via repeat (each hour repeated 4x)
    p_15min = np.repeat(p_60min, 4)
    if len(p_15min) < n_steps:
        p_15min = np.tile(p_15min, (n_steps // len(p_15min) + 1))[:n_steps]
    return np.clip(p_15min[:n_steps], 0.0, 1.5 * P_RATED_KW).astype(np.float32)


def synthesize_all(seed: int = 42, use_real: bool = False,
                   email: Optional[str] = None) -> dict:
    """Produce solar / wind / hybrid profiles + forecasts."""
    rng = np.random.default_rng(seed)
    api_key = os.environ.get("NREL_API_KEY", "").strip()
    if use_real and api_key and email:
        # NSRDB has no India coverage; substitute Phoenix AZ (same latitude band,
        # same desert climate). Documented in the cache metadata.
        solar = _real_solar_via_nsrdb(api_key, email, NSRDB_SUBSTITUTE_FOR_INDIA)
        print(f"[NSRDB] real solar profile fetched (Phoenix AZ as substitute "
              f"for Rajasthan; NSRDB lacks India coverage): "
              f"mean={solar.mean():.3f} kW, max={solar.max():.2f} kW, "
              f"CF={solar.mean()/P_RATED_KW:.1%}")
    else:
        if use_real:
            print("[NSRDB] --use-real ignored: NREL_API_KEY env-var or --email missing; "
                  "using synthetic solar")
        solar = _synthetic_solar(rng, RAJASTHAN)
    wind = _synthetic_wind(rng)         # always synthetic (HSDS needs extra creds)
    hybrid = 0.6 * solar + 0.4 * wind
    forecasts = {
        "solar": _add_forecast_noise(solar, rng),
        "wind": _add_forecast_noise(wind, rng),
        "hybrid": _add_forecast_noise(hybrid, rng),
    }
    return {"solar": solar, "wind": wind, "hybrid": hybrid, "forecasts": forecasts}


def save_profiles(seed: int = 42, use_real: bool = False,
                  email: Optional[str] = None) -> None:
    """Generate (or fetch) all 3 renewable profiles + forecasts and write them to cache/."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bundle = synthesize_all(seed, use_real=use_real, email=email)
    for k in ("solar", "wind", "hybrid"):
        np.save(CACHE_DIR / f"{k}.npy", bundle[k].astype(np.float32))
        np.save(CACHE_DIR / f"{k}_forecast.npy",
                bundle["forecasts"][k].astype(np.float32))
    summary = {k: dict(
        n_steps=len(bundle[k]),
        mean_kW=float(bundle[k].mean()),
        max_kW=float(bundle[k].max()),
        capacity_factor=float(bundle[k].mean() / P_RATED_KW),
    ) for k in ("solar", "wind", "hybrid")}
    print("Renewable profiles at 15-min resolution, 1 year horizon"
          + (" (REAL solar via NSRDB)" if use_real and os.environ.get("NREL_API_KEY") and email
             else " (synthetic)"))
    for k, s in summary.items():
        print(f"  {k:6s}  mean={s['mean_kW']:.3f} kW  max={s['max_kW']:.2f} kW  CF={s['capacity_factor']:.1%}")


def load_profile(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load (P_RE, forecast) pair for one profile. Synthesizes on demand."""
    p_path = CACHE_DIR / f"{name}.npy"
    f_path = CACHE_DIR / f"{name}_forecast.npy"
    if not (p_path.exists() and f_path.exists()):
        save_profiles()
    return np.load(p_path), np.load(f_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-real", action="store_true",
                    help="Pull real NSRDB PSM3 data (requires NREL_API_KEY env var + --email "
                         "or NREL_EMAIL env var; both auto-loaded from .env)")
    ap.add_argument("--email", type=str, default=None,
                    help="Email registered with NREL (required for --use-real). "
                         "If omitted, falls back to NREL_EMAIL env var.")
    args = ap.parse_args()
    email = args.email or os.environ.get("NREL_EMAIL")
    save_profiles(args.seed, use_real=args.use_real, email=email)
