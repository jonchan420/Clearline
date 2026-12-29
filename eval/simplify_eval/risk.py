"""Risk-ranked review queue and conformal review thresholds.

Question: if reviewers can only inspect a fraction of outputs, which ones should they see?

Scorers compared (all evaluated out-of-fold with folds split by source document):
  verifier_any_flag   the current product rule — review anything the Verifier flags
  verifier_flag_frac  fraction of facts flagged
  logreg_cheap        logistic regression on source + change features (no Verifier call needed)
  logreg_all          logistic regression on all features
  hgb_all             gradient-boosted trees on all features

Two calibrated thresholds turn a score into a decision with a stated guarantee:
  CRC (conformal risk control, Angelopoulos et al. 2022): choose the review threshold so that the
      expected fraction of erroneous outputs that skip review is at most alpha.
  LTT (learn-then-test, Angelopoulos et al. 2021): choose the largest auto-approve set such that,
      with probability at least 1 - delta over the calibration draw, the fraction of all outputs that
      are auto-approved *and* erroneous is at most alpha.
Both assume calibration and test outputs are exchangeable. Splits are made by source document; outputs
from one document are not independent, so the guarantees are approximate and are checked empirically
over repeated splits.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features as F
from .experiment import exp_dir, read_jsonl, results_by_job
from .stats import cluster_bootstrap

BUDGETS = (0.1, 0.2, 0.3)


# ------------------------------------------------------------------ dataset


def synthetic_dataset(name: str, model: str, labels: dict[str, int] | None = None) -> pd.DataFrame:
    """Items = bases + perturbations verified by `model`. y = 1 for injected errors, 0 for faithful
    identity bases and their controls. Writer-origin bases need a human label (`labels`) to be used."""
    d = exp_dir(name)
    bases = {b["base_id"]: b for b in read_jsonl(d / "bases.jsonl")}
    results = results_by_job(d)
    labels = labels or {}
    rows = []

    def add(item_id, base, sections, kind, operator, severity, y):
        r = results.get(f"v|{model}|{item_id}")
        if not r or not r.get("ok") or y is None:
            return
        cand = "\n\n".join(s["text"] for s in sections)
        rows.append(
            {
                "item_id": item_id, "doc_id": base["doc_id"], "excerpt_id": base["excerpt_id"], "domain": base["domain"],
                "origin": base["origin"], "item_kind": kind, "operator": operator, "severity": severity, "y": y, "model": model,
                **F.text_features(base["source"], cand), **F.verifier_features(r["result"]),
            }
        )

    for b in bases.values():
        y0 = 0 if b["origin"] == "source" else labels.get(b["base_id"])
        add(b["base_id"], b, b["sections"], "base", "none", "none", y0)
    for p in read_jsonl(d / "perturbations.jsonl"):
        b = bases[p["base_id"]]
        y0 = 0 if b["origin"] == "source" else labels.get(b["base_id"])
        y = y0 if p["is_control"] else 1
        add(p["pert_id"], b, p["sections"], "control" if p["is_control"] else "error", p["operator"], p["severity"], y)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ ranking metrics


def recall_at_budget(scores: np.ndarray, y: np.ndarray, budget: float) -> float:
    """Expected share of positives inside the top `budget` fraction, breaking ties at random."""
    n, pos = len(y), y.sum()
    if pos == 0:
        return math.nan
    capacity = budget * n
    order = np.argsort(-scores, kind="stable")
    s, t = scores[order], y[order]
    caught, used, i = 0.0, 0.0, 0
    while i < n and used < capacity:
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        size = j - i
        take = min(size, capacity - used)
        caught += t[i:j].sum() * take / size
        used += take
        i = j
    return caught / pos


def review_rate_for_recall(scores: np.ndarray, y: np.ndarray, target: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if recall_at_budget(scores, y, mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def _metrics(df: pd.DataFrame, col: str) -> dict:
    s, y = df[col].to_numpy(float), df["y"].to_numpy(int)
    out = {"auroc": roc_auc_score(y, s) if 0 < y.sum() < len(y) else math.nan, "avg_precision": average_precision_score(y, s) if y.sum() else math.nan}
    for b in BUDGETS:
        out[f"recall@{int(b * 100)}%"] = recall_at_budget(s, y, b)
    out["review_rate_for_90%_recall"] = review_rate_for_recall(s, y, 0.9)
    return out


# ------------------------------------------------------------------ out-of-fold scores


def _models(cols_cheap: list[str], cols_all: list[str]):
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))  # noqa: E731
    return {
        "logreg_cheap": (lr, cols_cheap),
        "logreg_all": (lr, cols_all),
        "hgb_all": (lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=200, class_weight="balanced", random_state=0), cols_all),
    }


def oof_scores(df: pd.DataFrame, n_splits: int = 5, seed: int = 0, extra_cols: list[str] | None = None) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    df["verifier_any_flag"] = df["v_any_flag"].astype(float)
    df["verifier_flag_frac"] = df["v_flag_frac"].astype(float)
    cheap = F.SOURCE + F.CHANGE
    full = cheap + F.VERIFIER + (extra_cols or [])
    folds = GroupKFold(n_splits=min(n_splits, df["doc_id"].nunique()), shuffle=True, random_state=seed)
    for name, (factory, cols) in _models(cheap, full).items():
        df[name] = np.nan
        for train, test in folds.split(df, df["y"], df["doc_id"]):
            if df.loc[train, "y"].nunique() < 2:
                continue
            model = factory().fit(F.finite(df.loc[train], cols), df.loc[train, "y"])
            df.loc[test, name] = model.predict_proba(F.finite(df.loc[test], cols))[:, 1]
    return df


SCORERS = ["verifier_any_flag", "verifier_flag_frac", "logreg_cheap", "logreg_all", "hgb_all"]


def compare_scorers(oof: pd.DataFrame, n_boot: int = 300) -> pd.DataFrame:
    rows = []
    for s in SCORERS:
        if s not in oof or oof[s].isna().any():
            continue
        m = _metrics(oof, s)
        stats = {
            "auroc": lambda d: roc_auc_score(d["y"], d[s]) if 0 < d["y"].sum() < len(d) else math.nan,
            "recall@20%": lambda d: recall_at_budget(d[s].to_numpy(float), d["y"].to_numpy(int), 0.2),
        }
        for key, fn in stats.items():
            _, lo, hi = cluster_bootstrap(oof, fn, n_boot=n_boot)
            m[f"{key}_lo"], m[f"{key}_hi"] = lo, hi
        rows.append({"scorer": s, **m})
    return pd.DataFrame(rows)


def budget_curve(oof: pd.DataFrame, grid: np.ndarray | None = None) -> pd.DataFrame:
    grid = np.linspace(0, 1, 51) if grid is None else grid
    y = oof["y"].to_numpy(int)
    return pd.DataFrame([{"scorer": s, "budget": b, "recall": recall_at_budget(oof[s].to_numpy(float), y, b)} for s in SCORERS if s in oof and not oof[s].isna().any() for b in grid])


def coefficients(df: pd.DataFrame) -> pd.DataFrame:
    cols = F.SOURCE + F.CHANGE + F.VERIFIER
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")).fit(F.finite(df, cols), df["y"])
    coef = model[-1].coef_[0]
    family = {c: fam for fam, cs in F.FAMILIES.items() for c in cs}
    return pd.DataFrame({"feature": cols, "family": [family[c] for c in cols], "std_coef": coef}).sort_values("std_coef", key=abs, ascending=False)


# ------------------------------------------------------------------ conformal thresholds


def crc_threshold(pos_scores: np.ndarray, alpha: float) -> float:
    """Review when score >= threshold. Guarantees E[miss rate on a new erroneous output] <= alpha."""
    n = len(pos_scores)
    k = math.floor(alpha * (n + 1) - 1)  # number of calibration positives allowed strictly below
    if k < 0:
        return -math.inf
    s = np.sort(pos_scores)
    return float(s[k]) if k < n else math.inf


def ltt_threshold(scores: np.ndarray, y: np.ndarray, alpha: float, delta: float) -> float:
    """Auto-approve when score < threshold. With prob >= 1 - delta, P(approved and erroneous) <= alpha.
    Fixed-sequence test over thresholds ordered from approving nothing to approving everything."""
    n = len(y)
    best = -math.inf
    for lam in np.concatenate([np.unique(scores), [math.inf]]):
        k = int(((scores < lam) & (y == 1)).sum())
        if binom.cdf(k, n, alpha) <= delta:
            best = lam
        else:
            break
    return float(best)


def _hb_pvalue(risk_hat: float, n: int, alpha: float) -> float:
    """Hoeffding–Bentkus p-value for H0: mean loss > alpha, losses in [0, 1] (Bates et al. 2021)."""
    if risk_hat >= alpha:
        return 1.0
    a = max(risk_hat, 1e-12)
    h1 = a * math.log(a / alpha) + (1 - a) * math.log((1 - a) / (1 - alpha))
    return min(math.exp(-n * h1), math.e * binom.cdf(math.ceil(n * risk_hat), n, alpha))


def ltt_threshold_by_doc(scores: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float, delta: float) -> float:
    """LTT with documents as the exchangeable unit: each document contributes the share of its outputs
    that are auto-approved and erroneous. Valid when documents (not outputs) are exchangeable."""
    uniq, inv = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inv)
    best = -math.inf
    for lam in np.concatenate([np.unique(scores), [math.inf]]):
        per_doc = np.bincount(inv, weights=((scores < lam) & (y == 1)).astype(float)) / sizes
        if _hb_pvalue(float(per_doc.mean()), len(uniq), alpha) <= delta:
            best = lam
        else:
            break
    return float(best)


def doc_weighted_risk(scores: np.ndarray, y: np.ndarray, groups: np.ndarray, lam: float) -> float:
    uniq, inv = np.unique(groups, return_inverse=True)
    return float((np.bincount(inv, weights=((scores < lam) & (y == 1)).astype(float)) / np.bincount(inv)).mean())


def rebalance(df: pd.DataFrame, prevalence: float, seed: int = 0) -> pd.DataFrame:
    """Subsample positives so they make up `prevalence` of items (synthetic sets are mostly errors)."""
    pos, neg = df[df["y"] == 1], df[df["y"] == 0]
    want = int(round(prevalence * len(neg) / (1 - prevalence)))
    if want >= len(pos):
        return df
    return pd.concat([neg, pos.sample(want, random_state=seed)]).sort_index()


def conformal_validity(oof: pd.DataFrame, scorer: str, alpha: float = 0.1, delta: float = 0.1, ltt_alpha: float = 0.02, repeats: int = 300, seed: int = 0) -> pd.DataFrame:
    """Repeated 50/50 splits by document: calibrate on one half, measure on the other."""
    rng = np.random.default_rng(seed)
    docs = oof["doc_id"].unique()
    rows = []
    for r in range(repeats):
        cal_docs = set(rng.choice(docs, size=len(docs) // 2, replace=False))
        cal, test = oof[oof["doc_id"].isin(cal_docs)], oof[~oof["doc_id"].isin(cal_docs)]
        cs, cy = cal[scorer].to_numpy(float), cal["y"].to_numpy(int)
        ts, ty = test[scorer].to_numpy(float), test["y"].to_numpy(int)
        if cy.sum() == 0 or ty.sum() == 0:
            continue
        lam_crc = crc_threshold(cs[cy == 1], alpha)
        lam_ltt = ltt_threshold(cs, cy, ltt_alpha, delta)
        lam_doc = ltt_threshold_by_doc(cs, cy, cal["doc_id"].to_numpy(), ltt_alpha, delta)
        tg = test["doc_id"].to_numpy()
        rows.append(
            {
                "repeat": r,
                "crc_threshold": lam_crc,
                "crc_test_miss_rate": float((ts[ty == 1] < lam_crc).mean()),
                "crc_test_review_rate": float((ts >= lam_crc).mean()),
                "ltt_threshold": lam_ltt,
                "ltt_test_shipped_error_rate": float(((ts < lam_ltt) & (ty == 1)).mean()),
                "ltt_test_auto_approve_rate": float((ts < lam_ltt).mean()),
                "ltt_doc_threshold": lam_doc,
                "ltt_doc_test_shipped_error_rate": doc_weighted_risk(ts, ty, tg, lam_doc),
                "ltt_doc_test_auto_approve_rate": float((ts < lam_doc).mean()),
            }
        )
    return pd.DataFrame(rows)


def conformal_summary(valid: pd.DataFrame, alpha: float, ltt_alpha: float, delta: float) -> dict:
    return {
        "alpha": alpha,
        "crc_mean_test_miss_rate": valid["crc_test_miss_rate"].mean(),
        "crc_mean_review_rate": valid["crc_test_review_rate"].mean(),
        "ltt_alpha": ltt_alpha,
        "delta": delta,
        "ltt_violation_rate": (valid["ltt_test_shipped_error_rate"] > ltt_alpha).mean(),
        "ltt_mean_auto_approve_rate": valid["ltt_test_auto_approve_rate"].mean(),
        "ltt_doc_violation_rate": (valid["ltt_doc_test_shipped_error_rate"] > ltt_alpha).mean(),
        "ltt_doc_mean_auto_approve_rate": valid["ltt_doc_test_auto_approve_rate"].mean(),
        "repeats": len(valid),
    }
