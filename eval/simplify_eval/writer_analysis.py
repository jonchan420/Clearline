"""Experiment 2: the simplicity–accuracy tradeoff.

Same excerpts rewritten at target grades 6, 7 and 8 with two Writer prompts (a basic plain-language
prompt and the app's preservation-focused Clearline prompt). For each output we measure:

  achieved grade      the app's Flesch–Kincaid estimate, and whether it met the target
  verifier flags      facts the Verifier marked changed / missing / uncertain, by fact category
  code checks         numbers and dates from the source that disappeared
  human labels        (when available) whether a reviewer found a substantive error

Category-level analysis answers questions such as "does aggressive simplification drop conditions
more than deadlines?". Differences between conditions use a paired cluster bootstrap over source
documents, because every condition rewrites the same excerpts.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .experiment import exp_dir, read_jsonl, results_by_job
from .features import text_features
from .stats import cluster_bootstrap

FLAGGED = {"changed", "missing", "uncertain"}


def outputs(name: str, labels: dict[str, dict] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-output table, per-fact table) for every Writer output × Verifier model."""
    d = exp_dir(name)
    jobs = read_jsonl(d / "jobs.jsonl")
    results = results_by_job(d)
    labels = labels or {}
    writer = {j["job_id"]: j for j in jobs if j["request"]["action"] == "transform"}
    out_rows, fact_rows = [], []
    for j in jobs:
        if j["request"]["action"] != "verify" or j["meta"].get("target_kind") != "writer_output":
            continue
        w = writer[j["meta"]["target_id"]]
        rw, rv = results.get(w["job_id"]), results.get(j["job_id"])
        if not (rw and rw.get("ok") and rv and rv.get("ok")):
            continue
        cand = "\n\n".join(s["text"] for s in rw["result"]["sections"])
        facts = rv["result"]["facts"]
        tf = text_features(w["request"]["source"], cand)
        lab = labels.get(w["job_id"], {})
        target = int(w["meta"]["grade"])
        grade = rw["result"].get("readingGrade")
        out_rows.append(
            {
                "output_id": w["job_id"], "verifier": j["model"], **{k: w["meta"][k] for k in ("excerpt_id", "doc_id", "domain", "variant", "grade", "writer_model", "language")},
                "achieved_grade": grade, "met_target": grade is not None and grade <= target + 0.5, "grade_gap": (grade - target) if grade is not None else math.nan,
                "length_ratio": tf["length_ratio"], "numbers_lost": tf["numbers_lost"], "dates_lost": tf["dates_lost"],
                "n_facts": len(facts), "n_flagged": sum(f["status"] in FLAGGED for f in facts), "any_flag": any(f["status"] in FLAGGED for f in facts),
                "writer_cost": (rw.get("usage") or {}).get("cost"), "writer_latency_ms": rw.get("latency_ms"),
                "human_error": lab.get("has_error"), "human_severity": lab.get("severity"),
            }
        )
        for f in facts:
            fact_rows.append({"output_id": w["job_id"], "verifier": j["model"], "doc_id": w["meta"]["doc_id"], "variant": w["meta"]["variant"], "grade": target, "category": f["category"], "status": f["status"], "flagged": f["status"] in FLAGGED})
    return pd.DataFrame(out_rows), pd.DataFrame(fact_rows)


def condition_table(out: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    rows = []
    for (variant, grade), g in out.groupby(["variant", "grade"]):
        row = {"variant": variant, "grade": grade, "n": len(g)}
        for col in ("achieved_grade", "met_target", "any_flag", "n_flagged", "numbers_lost", "length_ratio"):
            point, lo, hi = cluster_bootstrap(g, lambda x, c=col: x[c].astype(float).mean(), n_boot=n_boot)
            row[col], row[f"{col}_lo"], row[f"{col}_hi"] = point, lo, hi
        if g["human_error"].notna().any():
            row["human_error_rate"] = g["human_error"].dropna().astype(float).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def category_rates(facts: pd.DataFrame) -> pd.DataFrame:
    """Share of facts flagged, by fact category × variant × grade."""
    return facts.groupby(["variant", "grade", "category"]).agg(n=("flagged", "size"), flagged_rate=("flagged", "mean")).reset_index()


def paired_difference(out: pd.DataFrame, col: str, a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of `col` under condition b minus condition a, paired by excerpt, CI by document bootstrap."""
    sel = lambda cond: out.loc[np.logical_and.reduce([out[k] == v for k, v in cond.items()])].set_index("excerpt_id")[col].astype(float)  # noqa: E731
    pa, pb = sel(a), sel(b)
    common = pa.index.intersection(pb.index)
    diff = pd.DataFrame({"diff": pb[common] - pa[common], "doc_id": out.drop_duplicates("excerpt_id").set_index("excerpt_id").loc[common, "doc_id"]})
    point, lo, hi = cluster_bootstrap(diff, lambda x: x["diff"].mean(), n_boot=n_boot, seed=seed)
    return {"metric": col, "a": a, "b": b, "n_pairs": len(common), "diff": point, "lo": lo, "hi": hi}
