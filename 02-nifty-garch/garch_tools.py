"""Five helpers from the video 01 module (fat_tails.py), copied without change, so this folder runs on its own.

Daily returns are log returns: r_t = ln(P_t / P_t-1). The GARCH fit works on returns in percent.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd


def log_returns(px: pd.Series) -> pd.Series:
    return np.log(px).diff().dropna().rename("r")


def zscores(r: pd.Series) -> pd.Series:
    return (r - r.mean()) / r.std()


def fit_garch(r: pd.Series, dist: str = "t"):
    """GARCH(1, 1) with a constant mean, on returns in percent. Raises if the optimiser did not converge."""
    from arch import arch_model
    res = arch_model(100 * r, vol="GARCH", p=1, q=1, dist=dist).fit(disp="off")
    if res.convergence_flag != 0:
        raise RuntimeError(f"GARCH did not converge (flag {res.convergence_flag})")
    return res


def adjacent_pairs(hits) -> dict:
    """Breaches on two sessions in a row, and the chance of at least one such pair if the same number of breaches
    fell on random sessions (1 − C(n − h + 1, h) / C(n, h)). A small-sample check next to Christoffersen."""
    h = np.asarray(hits, dtype=bool)
    n, x = len(h), int(h.sum())
    pairs = int((h[1:] & h[:-1]).sum())
    p_any = 1 - math.comb(n - x + 1, x) / math.comb(n, x) if x > 1 else 0.0
    return {"pairs": pairs, "p_at_least_one_pair_random": float(p_any)}


def closes_sha256(px: pd.Series) -> str:
    """SHA-256 of the closes themselves (one "YYYY-MM-DD,close" line per day, 4 decimals). Two files with the same
    closes in the window give the same hash, whatever their layout."""
    text = "".join(f"{d:%Y-%m-%d},{v:.4f}\n" for d, v in px.items())
    return hashlib.sha256(text.encode()).hexdigest()
