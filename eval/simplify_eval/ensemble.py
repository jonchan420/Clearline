"""Do different Verifier models miss the same errors?

If misses were independent, reviewing whatever *any* of k verifiers flags would catch
1 - prod(miss_m) of errors. Correlated misses make the observed union recall lower than that.
This module measures pairwise miss correlation, observed vs independence-predicted union recall,
and the cost / recall / false-alarm frontier over every subset of verifier models.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd


def _matrix(scored: pd.DataFrame, kind: str, col: str) -> pd.DataFrame:
    sub = scored[(scored["item_kind"] == kind) & scored["ok"]]
    wide = sub.pivot_table(index="item_id", columns="model", values=col, aggfunc="first").dropna()
    return wide.astype(int)


def model_summary(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in scored.groupby("model"):
        err = g[(g["item_kind"] == "error") & g["ok"]]
        ctl = g[(g["item_kind"] == "control") & g["ok"]]
        base = g[g["item_kind"] == "base"]
        cost = pd.to_numeric(g["cost"], errors="coerce")
        rows.append(
            {
                "model": model,
                "recall_localized": err["detected"].astype(float).mean(),
                "recall_any_flag": err["any_flag"].mean(),
                "control_false_alarm": ctl["detected"].astype(float).mean(),
                "base_flag_rate": base.loc[base["ok"], "any_flag"].mean(),
                "schema_or_call_failure": 1 - g["ok"].mean(),
                "mean_cost_usd": cost.mean(),
                "p50_latency_s": pd.to_numeric(g["latency_ms"], errors="coerce").median() / 1000,
                "n_errors": len(err),
            }
        )
    return pd.DataFrame(rows).sort_values("recall_localized", ascending=False)


def miss_correlation(scored: pd.DataFrame) -> pd.DataFrame:
    """Pairwise: P(B misses), P(B misses | A misses), lift, and the phi coefficient of miss indicators."""
    miss = 1 - _matrix(scored, "error", "detected")
    rows = []
    for a, b in itertools.permutations(miss.columns, 2):
        pa, pb = miss[a].mean(), miss[b].mean()
        both = (miss[a] & miss[b]).mean()
        cond = both / pa if pa else math.nan
        denom = math.sqrt(pa * (1 - pa) * pb * (1 - pb))
        rows.append({"model_a": a, "model_b": b, "p_miss_b": pb, "p_miss_b_given_a": cond, "lift": cond / pb if pb else math.nan, "phi": (both - pa * pb) / denom if denom else math.nan, "n": len(miss)})
    return pd.DataFrame(rows)


def subset_frontier(scored: pd.DataFrame) -> pd.DataFrame:
    """Union rule ('review if any verifier in S flags the error location') for every subset S."""
    det = _matrix(scored, "error", "detected")
    ctl = _matrix(scored, "control", "detected")
    base = scored[(scored["item_kind"] == "base") & scored["ok"]].pivot_table(index="item_id", columns="model", values="any_flag", aggfunc="first").dropna().astype(int)
    cost = scored.groupby("model")["cost"].apply(lambda c: pd.to_numeric(c, errors="coerce").mean())
    models = list(det.columns)
    rows = []
    for k in range(1, len(models) + 1):
        for subset in itertools.combinations(models, k):
            s = list(subset)
            observed = det[s].max(axis=1).mean()
            independent = 1 - np.prod([1 - det[m].mean() for m in s])
            rows.append(
                {
                    "models": " + ".join(s),
                    "k": k,
                    "union_recall": observed,
                    "independence_recall": independent,
                    "control_false_alarm": ctl[s].max(axis=1).mean() if len(ctl) else math.nan,
                    "base_any_flag": base[s].max(axis=1).mean() if len(base) else math.nan,
                    "cost_per_doc_usd": float(sum(cost.get(m, 0) or 0 for m in s)),
                }
            )
    df = pd.DataFrame(rows).sort_values("cost_per_doc_usd")
    best = -1.0
    df["pareto"] = False
    for i, r in df.iterrows():
        if r["union_recall"] > best + 1e-9:
            df.loc[i, "pareto"] = True
            best = r["union_recall"]
    return df
