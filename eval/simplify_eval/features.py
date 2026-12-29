"""Per-output features for predicting whether a rewrite contains a substantive error.

Three families, so their contribution can be compared:
  source    how hard the excerpt is (length, sentence length, grade, density of dates/amounts/conditions)
  change    cheap code checks between source and candidate (numbers lost/added, negation and
            obligation word deltas, exception words lost, length and grade change)
  verifier  what the Verifier reported (flag counts by status, quotation-validation failures)

The `change` family is English-only, like the app's readability estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .textutil import (
    DATE_RE,
    EXCEPTION_RE,
    MAY_RE,
    MUST_RE,
    NEGATION_RE,
    numbers,
    reading_grade,
    sentences,
    signal_counts,
    words,
)

SOURCE = ["src_words", "src_avg_sentence", "src_grade", "src_dates", "src_money", "src_numbers", "src_negations", "src_conditions", "src_exceptions", "src_must", "src_may"]
CHANGE = ["numbers_lost", "numbers_added", "dates_lost", "negation_delta", "must_delta", "may_delta", "exceptions_lost", "length_ratio", "grade_delta"]
VERIFIER = ["v_facts", "v_changed", "v_missing", "v_uncertain", "v_flag_frac", "v_quote_failures", "v_any_flag"]
FAMILIES = {"source": SOURCE, "change": CHANGE, "verifier": VERIFIER}


def text_features(source: str, candidate: str) -> dict:
    sc = signal_counts(source)
    src_words = len(words(source))
    sents = max(1, len(sentences(source)))
    cand_words = len(words(candidate))
    src_dates = {d.lower() for d in DATE_RE.findall(source)}
    cand_dates = {d.lower() for d in DATE_RE.findall(candidate)}
    sg, cg = reading_grade(source), reading_grade(candidate)
    return {
        "src_words": src_words,
        "src_avg_sentence": src_words / sents,
        "src_grade": sg,
        **{f"src_{k}": v for k, v in sc.items() if f"src_{k}" in SOURCE},
        "numbers_lost": len(numbers(source) - numbers(candidate)),
        "numbers_added": len(numbers(candidate) - numbers(source)),
        "dates_lost": len(src_dates - cand_dates),
        "negation_delta": abs(len(NEGATION_RE.findall(source)) - len(NEGATION_RE.findall(candidate))),
        "must_delta": abs(len(MUST_RE.findall(source)) - len(MUST_RE.findall(candidate))),
        "may_delta": abs(len(MAY_RE.findall(source)) - len(MAY_RE.findall(candidate))),
        "exceptions_lost": max(0, len(EXCEPTION_RE.findall(source)) - len(EXCEPTION_RE.findall(candidate))),
        "length_ratio": cand_words / max(1, src_words),
        "grade_delta": cg - sg,
    }


def verifier_features(result: dict | None) -> dict:
    facts = (result or {}).get("facts", [])
    n = len(facts)
    status = pd.Series([f["status"] for f in facts], dtype="object")
    quote_fail = sum("quotation could not be found" in f.get("explanation", "") for f in facts)
    flagged = int((status != "matched").sum()) if n else 0
    return {
        "v_facts": n,
        "v_changed": int((status == "changed").sum()) if n else 0,
        "v_missing": int((status == "missing").sum()) if n else 0,
        "v_uncertain": int((status == "uncertain").sum()) if n else 0,
        "v_flag_frac": flagged / n if n else 0.0,
        "v_quote_failures": quote_fail,
        "v_any_flag": int(flagged > 0),
    }


def ensemble_features(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Wide table: one row per item with each model's flag fraction plus agreement statistics."""
    wide = df.pivot_table(index="item_id", columns="model", values="v_flag_frac", aggfunc="first")[models]
    any_flag = df.pivot_table(index="item_id", columns="model", values="v_any_flag", aggfunc="first")[models]
    out = pd.DataFrame(index=wide.index)
    for m in models:
        out[f"flag_frac::{m}"] = wide[m]
    out["ens_models_flagging"] = any_flag.sum(axis=1)
    out["ens_disagree"] = ((any_flag.sum(axis=1) > 0) & (any_flag.sum(axis=1) < len(models))).astype(int)
    out["ens_flag_frac_std"] = wide.std(axis=1).fillna(0.0)
    return out.reset_index()


def finite(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return df[cols].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
