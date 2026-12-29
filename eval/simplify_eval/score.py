"""Score Verifier outputs against perturbations with known locations.

A perturbation counts as *detected* when the Verifier flags (changed / missing / uncertain) a fact
at the location of the edit in the perturbed run, and did not already flag that location in the
unperturbed base run. Location is matched on either side:

  output side  a flagged fact's outputQuote overlaps the edited span (or, for an in-sentence
               deletion, the sentence that lost words)
  source side  a flagged fact's sourceQuote contains the replaced text, or most of the deleted
               content words, and overlaps the anchor sentence

Document-level signals ("any flag", "more flags than the base") are recorded too, because the
product decision — send this output to a human or not — is made per document.
"""

from __future__ import annotations

import re

import pandas as pd

from .experiment import exp_dir, read_jsonl, results_by_job
from .textutil import jaccard, sentences, words

FLAGGED = {"changed", "missing", "uncertain"}
STOP = set(
    "a an the of to in on for and or but if is are was were be been by at as with from that this it its you your "
    "they their we our he she his her not no can may must will would should".split()
)


def content_words(text: str) -> set[str]:
    return {w for w in words(text) if w not in STOP and len(w) > 2}


def _occurrences(quote: str, text: str) -> list[tuple[int, int]]:
    if not quote:
        return []
    return [(m.start(), m.start() + len(quote)) for m in re.finditer(re.escape(quote), text)]


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _sentence_span(text: str, pos: int) -> tuple[int, int] | None:
    for s, e, _ in sentences(text):
        if s <= pos <= e:
            return (s, e)
    return None


def _window(p: dict, text: str, side: str) -> tuple[int, int] | None:
    start, end = (p["new_start"], p["new_end"]) if side == "new" else (p["base_start"], p["base_end"])
    if p["kind"] == "insert" and side == "base":
        return None  # the added claim does not exist in the base
    if p["kind"] == "delete" and side == "new":
        old = p["old_text"]
        removed_whole_sentence = bool(re.search(r"[.!?]\s*$", old)) or p["operator"] == "sentence_drop" or old.lstrip("\n").startswith("•")
        return None if removed_whole_sentence else _sentence_span(text, start)
    return (start, max(end, start + 1))


def localize(p: dict, facts: list[dict], text: str, side: str) -> tuple[bool, str]:
    window = _window(p, text, side)
    old = p["old_text"].strip()
    old_words = content_words(old)
    for f in facts:
        if f.get("status") not in FLAGGED:
            continue
        if window:
            for occ in _occurrences(f.get("outputQuote", ""), text):
                if _overlaps(occ, window):
                    return True, f"output:{f.get('id')}"
        sq = f.get("sourceQuote") or ""
        if not sq or p["kind"] == "insert":
            continue
        near = jaccard(sq, p["anchor"])
        if p["kind"] == "replace" and len(old) >= 2 and old.lower() in sq.lower() and near >= 0.3:
            return True, f"source:{f.get('id')}"
        if p["kind"] == "delete":
            if old_words and len(old_words & content_words(sq)) / len(old_words) >= 0.6 and near >= 0.2:
                return True, f"source:{f.get('id')}"
            if not old_words and near >= 0.4:
                return True, f"source:{f.get('id')}"
    return False, ""


def _n_flagged(result: dict | None) -> int:
    return sum(f["status"] in FLAGGED for f in (result or {}).get("facts", []))


def score_synthetic(name: str) -> pd.DataFrame:
    """One row per (verifier model, perturbation) plus one per (model, base) for doc-level specificity."""
    d = exp_dir(name)
    bases = {b["base_id"]: b for b in read_jsonl(d / "bases.jsonl")}
    perts = read_jsonl(d / "perturbations.jsonl")
    results = results_by_job(d)
    models = sorted({j["model"] for j in read_jsonl(d / "jobs.jsonl")})
    rows = []
    for model in models:
        for b in bases.values():
            r = results.get(f"v|{model}|{b['base_id']}")
            rows.append(
                {
                    "model": model, "item_id": b["base_id"], "base_id": b["base_id"], "excerpt_id": b["excerpt_id"], "doc_id": b["doc_id"], "domain": b["domain"],
                    "origin": b["origin"], "item_kind": "base", "operator": "none", "error_type": "none", "severity": "none", "is_control": False, "has_error": False,
                    "ok": bool(r and r.get("ok")), "n_flagged": _n_flagged(r and r.get("result")), "n_facts": len((r or {}).get("result", {}).get("facts", [])) if r and r.get("ok") else 0,
                    "cost": ((r or {}).get("usage") or {}).get("cost"), "latency_ms": (r or {}).get("latency_ms"),
                }
            )
        for p in perts:
            b = bases[p["base_id"]]
            r_new = results.get(f"v|{model}|{p['pert_id']}")
            r_base = results.get(f"v|{model}|{p['base_id']}")
            ok = bool(r_new and r_new.get("ok") and r_base and r_base.get("ok"))
            row = {
                "model": model, "item_id": p["pert_id"], "base_id": p["base_id"], "excerpt_id": b["excerpt_id"], "doc_id": b["doc_id"], "domain": b["domain"],
                "origin": b["origin"], "item_kind": "control" if p["is_control"] else "error", "operator": p["operator"], "error_type": p["error_type"],
                "severity": p["severity"], "is_control": p["is_control"], "has_error": not p["is_control"], "ok": ok,
                "cost": ((r_new or {}).get("usage") or {}).get("cost"), "latency_ms": (r_new or {}).get("latency_ms"),
            }
            if ok:
                new_text = "\n\n".join(s["text"] for s in p["sections"])
                base_text = "\n\n".join(s["text"] for s in b["sections"])
                hit_new, why = localize(p, r_new["result"]["facts"], new_text, "new")
                hit_base, _ = localize(p, r_base["result"]["facts"], base_text, "base")
                n_new, n_base = _n_flagged(r_new["result"]), _n_flagged(r_base["result"])
                row |= {
                    "hit_new": hit_new, "hit_base": hit_base, "detected": hit_new and not hit_base, "match": why,
                    "n_flagged": n_new, "n_flagged_base": n_base, "flag_increase": n_new > n_base, "n_facts": len(r_new["result"]["facts"]),
                }
            rows.append(row)
    df = pd.DataFrame(rows)
    df["any_flag"] = df["n_flagged"].fillna(0) > 0
    return df
