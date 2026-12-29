"""Experiment layout, job generation, the rules-baseline runner and cost estimates.

An experiment is a directory under eval/runs/<name>/:

  config.json          parameters, git commit, creation time
  bases.jsonl          candidate documents before perturbation (identity source or Writer output)
  perturbations.jsonl  typed edits with offsets (synthetic experiments only)
  jobs.jsonl           one model call each: {job_id, model, writer?, request, meta}
  results.jsonl        appended by eval/runner/run-jobs.mjs (LLMs) or `simplify-eval rules` (baseline)
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import baseline_verifier, perturb
from .corpus import Excerpt, load

EVAL_ROOT = Path(__file__).resolve().parents[1]
RUNS = EVAL_ROOT / "runs"
CORPUS = EVAL_ROOT / "data/corpus/corpus.jsonl"
CACHE = EVAL_ROOT / ".cache"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def exp_dir(name: str) -> Path:
    return RUNS / name


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=EVAL_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _write_config(d: Path, config: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    config = {**config, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": _git_commit()}
    (d / "config.json").write_text(json.dumps(config, indent=2))


def _verify_request(source: str, sections: list[dict], language: str = "English") -> dict:
    return {"action": "verify", "source": source, "language": language, "sections": sections}


def _excerpt_meta(e: Excerpt) -> dict:
    return {"excerpt_id": e.excerpt_id, "doc_id": e.doc_id, "domain": e.domain}


def results_by_job(d: Path) -> dict[str, dict]:
    """Latest result per job id (a provider error may be followed by a successful retry)."""
    out: dict[str, dict] = {}
    for r in read_jsonl(d / "results.jsonl"):
        if r["job_id"] not in out or r.get("ok"):
            out[r["job_id"]] = r
    return out


# ------------------------------------------------------------------ experiment builders


def create_writer(name: str, models: list[str], variants: list[str], grades: list[str], language: str = "English", corpus_path: Path = CORPUS) -> Path:
    """Experiment 2: rewrite every excerpt at each target grade with each Writer prompt."""
    d = exp_dir(name)
    excerpts = load(corpus_path)
    jobs = []
    for e in excerpts:
        for model in models:
            for variant in variants:
                for grade in grades:
                    jobs.append(
                        {
                            "job_id": f"w|{model}|{variant}|g{grade}|{language}|{e.excerpt_id}",
                            "model": model,
                            "writer": variant,
                            "request": {"action": "transform", "source": e.text, "language": language, "grade": grade},
                            "meta": {**_excerpt_meta(e), "variant": variant, "grade": int(grade), "language": language, "writer_model": model},
                        }
                    )
    _write_config(d, {"kind": "writer", "models": models, "variants": variants, "grades": grades, "language": language, "corpus": str(corpus_path.relative_to(EVAL_ROOT)), "n_excerpts": len(excerpts)})
    write_jsonl(d / "jobs.jsonl", jobs)
    return d


def add_writer_verification(name: str, verifier_models: list[str]) -> int:
    """Append Verifier jobs for every successful Writer output in an experiment."""
    d = exp_dir(name)
    jobs = read_jsonl(d / "jobs.jsonl")
    have = {j["job_id"] for j in jobs}
    results = results_by_job(d)
    added = []
    for j in jobs:
        r = results.get(j["job_id"])
        if j["request"]["action"] != "transform" or not r or not r.get("ok"):
            continue
        for vm in verifier_models:
            job_id = f"v|{vm}|{j['job_id']}"
            if job_id in have:
                continue
            added.append(
                {
                    "job_id": job_id,
                    "model": vm,
                    "request": _verify_request(j["request"]["source"], r["result"]["sections"], j["request"]["language"]),
                    "meta": {**j["meta"], "target_id": j["job_id"], "target_kind": "writer_output"},
                }
            )
    append_jsonl(d / "jobs.jsonl", added)
    return len(added)


def _bases_from(base: str, excerpts: list[Excerpt]) -> list[dict]:
    if base == "source":
        return [
            {"base_id": f"{e.excerpt_id}|source", "origin": "source", "source": e.text, "sections": perturb.source_as_candidate(e.text), **_excerpt_meta(e)}
            for e in excerpts
        ]
    if base.startswith("run:"):
        src = exp_dir(base[4:])
        results = results_by_job(src)
        out = []
        for j in read_jsonl(src / "jobs.jsonl"):
            r = results.get(j["job_id"])
            if j["request"]["action"] != "transform" or j["request"]["language"] != "English" or not r or not r.get("ok"):
                continue
            out.append({"base_id": j["job_id"], "origin": "writer", "source": j["request"]["source"], "sections": r["result"]["sections"], "reading_grade": r["result"].get("readingGrade"), **j["meta"]})
        return out
    raise ValueError("base must be 'source' or 'run:<experiment>'")


def _balanced_subset(bases: list[dict], perts: list[dict], one_per_doc: bool, ops_per_base: int | None, seed: int) -> tuple[list[dict], list[dict]]:
    """Shrink a synthetic set for rate-limited runs while keeping it spread out and balanced.

    one_per_doc   keep one excerpt per source document (the one with the most applicable operators),
                  so every bootstrap cluster contributes and no document dominates
    ops_per_base  keep k perturbations per excerpt, always choosing the operators used least so far
    """
    rng = random.Random(seed)
    by_base: dict[str, list[dict]] = {}
    for p in perts:
        by_base.setdefault(p["base_id"], []).append(p)
    if one_per_doc:
        docs: dict[str, list[dict]] = {}
        for b in bases:
            docs.setdefault(b["doc_id"], []).append(b)
        bases = []
        for doc in sorted(docs):
            group = docs[doc]
            most = max(len({p["operator"] for p in by_base.get(b["base_id"], [])}) for b in group)
            bases.append(rng.choice([b for b in group if len({p["operator"] for p in by_base.get(b["base_id"], [])}) == most]))
    keep_ids = {b["base_id"] for b in bases}
    perts = [p for p in perts if p["base_id"] in keep_ids]
    if ops_per_base:
        counts: dict[str, int] = {}
        chosen = []
        order = sorted(keep_ids)
        rng.shuffle(order)
        # Bases with the fewest applicable operators choose first, so rare operators are not crowded out.
        order.sort(key=lambda bid: len({p["operator"] for p in by_base.get(bid, [])}))
        for bid in order:
            options = {p["operator"]: p for p in by_base.get(bid, [])}
            ranked = sorted(options, key=lambda op: (counts.get(op, 0), rng.random()))
            for op in ranked[:ops_per_base]:
                counts[op] = counts.get(op, 0) + 1
                chosen.append(options[op])
        perts = chosen
    return bases, perts


def create_synthetic(
    name: str,
    verifier_models: list[str],
    base: str = "source",
    seeds: list[int] = (0,),
    operators: list[str] | None = None,
    corpus_path: Path = CORPUS,
    one_per_doc: bool = False,
    ops_per_base: int | None = None,
    subset_seed: int = 0,
) -> Path:
    """Experiment 1: known meaning errors (and meaning-preserving controls) for Verifier recall and false alarms.
    Job ids depend only on model and item, so rerunning with an extra verifier keeps earlier results."""
    d = exp_dir(name)
    excerpts = load(corpus_path)
    bases = _bases_from(base, excerpts)
    perts, seen = [], set()
    for b in bases:
        for seed in seeds:
            for p in perturb.perturb_all(b["base_id"], b["sections"], operators, seed):
                key = (p.base_id, p.operator, p.base_start, p.new_text)
                if key in seen:  # a small candidate pool can repeat the same edit across seeds
                    continue
                seen.add(key)
                perts.append(p.to_dict())
    if one_per_doc or ops_per_base:
        bases, perts = _balanced_subset(bases, perts, one_per_doc, ops_per_base, subset_seed)
    by_base = {b["base_id"]: b for b in bases}
    jobs = []
    for model in verifier_models:
        for b in bases:
            jobs.append({"job_id": f"v|{model}|{b['base_id']}", "model": model, "request": _verify_request(b["source"], b["sections"]), "meta": {"target_id": b["base_id"], "target_kind": "base"}})
        for p in perts:
            b = by_base[p["base_id"]]
            jobs.append({"job_id": f"v|{model}|{p['pert_id']}", "model": model, "request": _verify_request(b["source"], p["sections"]), "meta": {"target_id": p["pert_id"], "target_kind": "perturbation"}})
    _write_config(
        d,
        {
            "kind": "synthetic", "base": base, "seeds": list(seeds), "operators": operators or list(perturb.OPERATORS), "verifier_models": verifier_models,
            "one_per_doc": one_per_doc, "ops_per_base": ops_per_base, "subset_seed": subset_seed, "n_bases": len(bases), "n_perturbations": len(perts),
        },
    )
    write_jsonl(d / "bases.jsonl", [{k: v for k, v in b.items()} for b in bases])
    write_jsonl(d / "perturbations.jsonl", perts)
    write_jsonl(d / "jobs.jsonl", jobs)
    return d


# ------------------------------------------------------------------ rules baseline runner


def check_evidence(facts: list[dict], source: str, output: str) -> list[dict]:
    """Port of checkEvidence in lib/clearline.ts (quotation validation)."""
    out = []
    for f in facts:
        if not f["sourceQuote"] or f["sourceQuote"] not in source:
            f = {**f, "status": "uncertain", "explanation": "The source quotation could not be found exactly. A human must check this evidence."}
        elif ((f["status"] in ("matched", "changed")) and not f["outputQuote"]) or (f["outputQuote"] and f["outputQuote"] not in output):
            f = {**f, "status": "uncertain", "explanation": "The output quotation could not be found exactly. A human must check this evidence."}
        out.append(f)
    return out


def run_rules(name: str) -> int:
    d = exp_dir(name)
    done = set(results_by_job(d))
    rows = []
    for j in read_jsonl(d / "jobs.jsonl"):
        if not j["model"].startswith("rules/") or j["job_id"] in done:
            continue
        req = j["request"]
        raw = baseline_verifier.verify(req["source"], req["sections"])
        output = "\n\n".join(s["text"] for s in req["sections"])
        result = {**raw, "facts": check_evidence(raw["facts"], req["source"], output)}
        rows.append({"job_id": j["job_id"], "model": j["model"], "action": "verify", "ok": True, "cached": False, "latency_ms": 0, "usage": {"cost": 0.0}, "prompt_sha": baseline_verifier.MODEL_ID, "result": result})
    append_jsonl(d / "results.jsonl", rows)
    return len(rows)


# ------------------------------------------------------------------ cost estimate

SYSTEM_PROMPT_CHARS = {"transform": 1300, "verify": 2400}


def model_catalog(refresh: bool = False) -> dict[str, dict]:
    path = CACHE / "openrouter-models.json"
    if refresh or not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=30) as resp:  # noqa: S310 - fixed public endpoint
            path.write_bytes(resp.read())
    return {m["id"]: m for m in json.loads(path.read_text())["data"]}


def estimate(name: str) -> list[dict]:
    """Rough spend per model: chars/4 tokens; verify output ≈ input size. Reasoning models can cost 2–3× more."""
    d = exp_dir(name)
    catalog = model_catalog()
    done = set(results_by_job(d))
    agg: dict[str, dict] = {}
    for j in read_jsonl(d / "jobs.jsonl"):
        m = j["model"]
        if m.startswith(("rules/", "stub/")) or j["job_id"] in done:
            continue
        req = j["request"]
        src = len(req["source"]) / 4
        cand = sum(len(s["text"]) + len(s["title"]) for s in req.get("sections") or []) / 4
        prompt = SYSTEM_PROMPT_CHARS[req["action"]] / 4 + src + cand + 30
        completion = src * 1.4 + 60 if req["action"] == "transform" else 0.9 * (src + cand) + 250
        a = agg.setdefault(m, {"model": m, "jobs": 0, "prompt_tokens": 0.0, "completion_tokens": 0.0})
        a["jobs"] += 1
        a["prompt_tokens"] += prompt
        a["completion_tokens"] += completion
    out = []
    for m, a in agg.items():
        info = catalog.get(m)
        if not info:
            a["usd"] = math.nan
            a["note"] = "not in OpenRouter catalog"
        else:
            p = info["pricing"]
            a["usd"] = a["prompt_tokens"] * float(p["prompt"]) + a["completion_tokens"] * float(p["completion"])
            sp = info.get("supported_parameters") or []
            a["note"] = "" if "structured_outputs" in sp else "no strict structured outputs"
        out.append(a)
    return out
