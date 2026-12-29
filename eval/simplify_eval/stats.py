"""Uncertainty helpers. Excerpts from one source document are correlated, so every aggregate CI
resamples whole documents (cluster bootstrap) rather than individual rows."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def cluster_bootstrap(
    df: pd.DataFrame,
    stat: Callable[[pd.DataFrame], float],
    cluster: str = "doc_id",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI of `stat`, resampling clusters with replacement."""
    point = stat(df)
    groups = [g for _, g in df.groupby(cluster, sort=False)]
    if len(groups) < 2:
        return point, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = np.arange(len(groups))
    draws = []
    for _ in range(n_boot):
        sample = pd.concat([groups[i] for i in rng.choice(idx, size=len(idx), replace=True)], ignore_index=True)
        value = stat(sample)
        if not math.isnan(value):
            draws.append(value)
    if not draws:
        return point, math.nan, math.nan
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def rate_table(df: pd.DataFrame, by: list[str], col: str, cluster: str = "doc_id", n_boot: int = 1000) -> pd.DataFrame:
    """Mean of a 0/1 column per group with Wilson and cluster-bootstrap intervals."""
    rows = []
    for keys, g in df.groupby(by, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        k, n = int(g[col].sum()), len(g)
        w_lo, w_hi = wilson(k, n)
        _, b_lo, b_hi = cluster_bootstrap(g, lambda x: x[col].mean(), cluster, n_boot=n_boot) if n else (math.nan, math.nan, math.nan)
        rows.append({**dict(zip(by, keys)), "n": n, "k": k, "rate": k / n if n else math.nan, "wilson_lo": w_lo, "wilson_hi": w_hi, "boot_lo": b_lo, "boot_hi": b_hi, "docs": g[cluster].nunique()})
    return pd.DataFrame(rows)
