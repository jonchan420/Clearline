"""Human labelling of Writer outputs: export a sheet, import it, measure agreement.

Reviewers judge each output against its source *without* seeing the Verifier's flags (shown flags
would anchor their judgement). The sheet is a CSV that opens in any spreadsheet. Columns to fill:

  has_error     1 if the output changes, drops or adds anything a reader could act on, else 0
  severity      critical | major | minor | none
  error_types   comma-separated: date, number, obligation, negation, exception, receipt_vs_sending,
                timing_or_threshold, condition, scope, omission, addition, other
  source_quote / output_quote / note   evidence for the most serious error
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import pandas as pd

from .experiment import exp_dir, read_jsonl, results_by_job

FIELDS = ["output_id", "excerpt_id", "domain", "source", "output", "has_error", "severity", "error_types", "source_quote", "output_quote", "note", "annotator"]


def export_sheet(name: str, path: Path, sample: int | None = None, seed: int = 0, overlap: float = 0.2) -> int:
    """Write a shuffled labelling sheet. `overlap` marks a share of rows for double annotation (kappa)."""
    d = exp_dir(name)
    results = results_by_job(d)
    rows = []
    for j in read_jsonl(d / "jobs.jsonl"):
        r = results.get(j["job_id"])
        if j["request"]["action"] != "transform" or not r or not r.get("ok"):
            continue
        out = "\n\n".join(f"## {s['title']}\n{s['text']}" for s in r["result"]["sections"])
        rows.append({"output_id": j["job_id"], "excerpt_id": j["meta"]["excerpt_id"], "domain": j["meta"]["domain"], "source": j["request"]["source"], "output": out})
    rng = random.Random(seed)
    rng.shuffle(rows)
    if sample:
        rows = rows[:sample]
    double = set(r["output_id"] for r in rows[: int(len(rows) * overlap)])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + ["double_annotate"])
        w.writeheader()
        for r in rows:
            w.writerow({**{k: "" for k in FIELDS}, **r, "double_annotate": int(r["output_id"] in double)})
    return len(rows)


def load_labels(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype=str).assign(file=str(p)) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["has_error"].notna() & (df["has_error"].str.strip() != "")]
    df["has_error"] = df["has_error"].str.strip().astype(int)
    df["annotator"] = df["annotator"].fillna(df["file"])
    return df


def consensus(df: pd.DataFrame) -> dict[str, dict]:
    """One label per output: an error if any annotator found one (conservative for a safety review)."""
    out = {}
    for oid, g in df.groupby("output_id"):
        sev_rank = {"critical": 3, "major": 2, "minor": 1, "none": 0}
        sev = max(g["severity"].fillna("none"), key=lambda s: sev_rank.get(str(s).strip().lower(), 0))
        out[oid] = {"has_error": int(g["has_error"].max()), "severity": sev, "n_annotators": g["annotator"].nunique()}
    return out


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Cohen's kappa on has_error for outputs labelled by two annotators."""
    wide = df.pivot_table(index="output_id", columns="annotator", values="has_error", aggfunc="first")
    rows = []
    cols = list(wide.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            both = wide[[cols[i], cols[j]]].dropna()
            if len(both) >= 5:
                rows.append({"a": cols[i], "b": cols[j], "n": len(both), "raw_agreement": (both[cols[i]] == both[cols[j]]).mean(), "kappa": cohen_kappa(both[cols[i]], both[cols[j]])})
    return pd.DataFrame(rows)
