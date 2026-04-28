"""Loads renewable power profiles from the cache, with on-demand synthesis."""

import numpy as np

from data.nsrdb_fetch import load_profile, EPISODE_STEPS


PROFILE_NAMES = ("solar", "wind", "hybrid")


def random_profile_window(rng: np.random.Generator, profile_name: str,
                          window_len: int = EPISODE_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """Return (P_RE, forecast) of length window_len starting at a random offset.
    For one-year arrays this is essentially the entire array; we just rotate."""
    pre, fore = load_profile(profile_name)
    n = len(pre)
    if window_len >= n:
        # just rotate the year by a random offset
        offset = int(rng.integers(0, n))
        return np.roll(pre, -offset), np.roll(fore, -offset)
    start = int(rng.integers(0, n - window_len))
    return pre[start:start + window_len].copy(), fore[start:start + window_len].copy()
