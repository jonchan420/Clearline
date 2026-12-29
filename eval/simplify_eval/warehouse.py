"""Load every experiment into one DuckDB file for ad-hoc SQL.

Tables: experiments, jobs, results, facts, perturbations, bases, detections.
Each row carries `experiment`, and model calls carry `model` and `prompt_sha`, so runs made with
different prompts or models never mix silently.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from . import score
from .experiment import EVAL_ROOT, RUNS, read_jsonl

DEFAULT = EVAL_ROOT / "warehouse.duckdb"


def build(path: Path = DEFAULT) -> dict[str, int]:
    frames: dict[str, list[pd.DataFrame]] = {k: [] for k in ("experiments", "jobs", "results", "facts", "perturbations", "bases", "detections")}
    for d in sorted(p for p in RUNS.iterdir() if (p / "config.json").exists()):
        name = d.name
        cfg = json.loads((d / "config.json").read_text())
        frames["experiments"].append(pd.DataFrame([{"experiment": name, "kind": cfg["kind"], "created": cfg.get("created"), "git_commit": cfg.get("git_commit"), "config": json.dumps(cfg)}]))
        jobs = read_jsonl(d / "jobs.jsonl")
        frames["jobs"].append(pd.DataFrame([{"experiment": name, "job_id": j["job_id"], "model": j["model"], "writer": j.get("writer"), "action": j["request"]["action"], "language": j["request"]["language"], "grade": j["request"].get("grade"), **{f"meta_{k}": v for k, v in j.get("meta", {}).items()}} for j in jobs]))
        res, facts = [], []
        for r in read_jsonl(d / "results.jsonl"):
            u = r.get("usage") or {}
            res.append({"experiment": name, "job_id": r["job_id"], "model": r["model"], "ok": r.get("ok"), "error_kind": r.get("error_kind"), "cached": r.get("cached"), "latency_ms": r.get("latency_ms"), "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"), "cost": u.get("cost"), "prompt_sha": r.get("prompt_sha"), "finished_at": r.get("finished_at"), "reading_grade": (r.get("result") or {}).get("readingGrade")})
            for f in (r.get("result") or {}).get("facts", []) if r.get("ok") else []:
                facts.append({"experiment": name, "job_id": r["job_id"], "model": r["model"], **{k: f.get(k) for k in ("id", "category", "label", "status", "sourceQuote", "outputQuote", "explanation", "section")}})
        frames["results"].append(pd.DataFrame(res))
        frames["facts"].append(pd.DataFrame(facts))
        if cfg["kind"] == "synthetic":
            perts = read_jsonl(d / "perturbations.jsonl")
            frames["perturbations"].append(pd.DataFrame([{k: v for k, v in p.items() if k != "sections"} | {"experiment": name} for p in perts]))
            frames["bases"].append(pd.DataFrame([{k: v for k, v in b.items() if k not in ("sections",)} | {"experiment": name} for b in read_jsonl(d / "bases.jsonl")]))
            if (d / "results.jsonl").exists():
                frames["detections"].append(score.score_synthetic(name).assign(experiment=name))
    con = duckdb.connect(str(path))
    counts = {}
    for table, parts in frames.items():
        parts = [p for p in parts if not p.empty]
        con.execute(f"DROP TABLE IF EXISTS {table}")
        if parts:
            df = pd.concat(parts, ignore_index=True)
            con.register("df", df)
            con.execute(f"CREATE TABLE {table} AS SELECT * FROM df")
            con.unregister("df")
            counts[table] = len(df)
    con.close()
    return counts
