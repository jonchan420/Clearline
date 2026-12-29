"""simplify-eval: build the corpus, create experiments, run the rules baseline, estimate cost, report."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from . import corpus, experiment as X, labels, perturb, report, warehouse

DEFAULT_VERIFIERS = ["rules/baseline-v1", "openai/gpt-4.1-mini"]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="simplify-eval", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("corpus", help="build or describe the benchmark corpus")
    c.add_argument("action", choices=["build", "stats"])

    s = sub.add_parser("synth", help="create a synthetic-error experiment")
    s.add_argument("name")
    s.add_argument("--verifiers", nargs="+", default=DEFAULT_VERIFIERS)
    s.add_argument("--base", default="source", help="'source' (identity copies) or 'run:<writer experiment>'")
    s.add_argument("--seeds", nargs="+", type=int, default=[0])
    s.add_argument("--operators", nargs="+", choices=list(perturb.OPERATORS))
    s.add_argument("--one-per-doc", action="store_true", help="keep one excerpt per source document")
    s.add_argument("--ops-per-base", type=int, help="keep k balanced perturbations per excerpt")
    s.add_argument("--subset-seed", type=int, default=0)

    w = sub.add_parser("writer", help="create a Writer experiment (grades × prompts)")
    w.add_argument("name")
    w.add_argument("--models", nargs="+", default=["openai/gpt-4.1-mini"])
    w.add_argument("--variants", nargs="+", default=["basic", "clearline"], choices=["basic", "clearline"])
    w.add_argument("--grades", nargs="+", default=["6", "7", "8"], choices=["6", "7", "8"])
    w.add_argument("--language", default="English")

    v = sub.add_parser("verify-writer", help="add Verifier jobs for finished Writer outputs")
    v.add_argument("name")
    v.add_argument("--verifiers", nargs="+", default=DEFAULT_VERIFIERS)

    for cmd, helptext in (("rules", "run the rules-baseline jobs"), ("estimate", "estimate LLM spend for unfinished jobs")):
        sp = sub.add_parser(cmd, help=helptext)
        sp.add_argument("name")

    r = sub.add_parser("report", help="score an experiment and write report/README.md")
    r.add_argument("name")
    r.add_argument("--risk-model")
    r.add_argument("--prevalence", type=float, default=0.25)
    r.add_argument("--alpha", type=float, default=0.1)
    r.add_argument("--ltt-alpha", type=float, default=0.05)
    r.add_argument("--delta", type=float, default=0.1)
    r.add_argument("--labels", nargs="*", type=Path, default=[])

    lb = sub.add_parser("labels", help="human labelling sheets and agreement")
    lb.add_argument("action", choices=["export", "agreement"])
    lb.add_argument("target", help="experiment name (export) or label CSVs (agreement)", nargs="+")
    lb.add_argument("--out", type=Path)
    lb.add_argument("--sample", type=int)

    sub.add_parser("warehouse", help="load every experiment into eval/warehouse.duckdb")

    a = p.parse_args(argv)
    if a.cmd == "corpus":
        if a.action == "build":
            corpus.build(X.EVAL_ROOT / "data/corpus/sources.json", X.CORPUS)
        ex = corpus.load(X.CORPUS)
        print(f"{len(ex)} excerpts from {len({e.doc_id for e in ex})} documents")
        print(dict(collections.Counter(e.domain for e in ex)))
    elif a.cmd == "synth":
        d = X.create_synthetic(a.name, a.verifiers, a.base, a.seeds, a.operators, one_per_doc=a.one_per_doc, ops_per_base=a.ops_per_base, subset_seed=a.subset_seed)
        cfg = json.loads((d / "config.json").read_text())
        print(f"{d}: {cfg['n_bases']} bases, {cfg['n_perturbations']} perturbations, {len(X.read_jsonl(d / 'jobs.jsonl'))} jobs")
    elif a.cmd == "writer":
        d = X.create_writer(a.name, a.models, a.variants, a.grades, a.language)
        print(f"{d}: {len(X.read_jsonl(d / 'jobs.jsonl'))} Writer jobs")
    elif a.cmd == "verify-writer":
        print(f"added {X.add_writer_verification(a.name, a.verifiers)} Verifier jobs")
    elif a.cmd == "rules":
        print(f"ran {X.run_rules(a.name)} rules-baseline jobs")
    elif a.cmd == "estimate":
        rows = X.estimate(a.name)
        total = 0.0
        for row in rows:
            total += 0 if row["usd"] != row["usd"] else row["usd"]
            print(f"{row['model']:40s} {row['jobs']:6d} jobs  ~${row['usd']:.2f}  {row['note']}")
        print(f"{'total':40s}               ~${total:.2f}  (rough; reasoning models can cost 2–3× more)")
    elif a.cmd == "report":
        cfg = json.loads((X.exp_dir(a.name) / "config.json").read_text())
        lab = labels.consensus(labels.load_labels(a.labels)) if a.labels else None
        if cfg["kind"] == "synthetic":
            path = report.synthetic_report(a.name, a.risk_model, a.prevalence, a.alpha, a.ltt_alpha, a.delta)
        else:
            path = report.writer_report(a.name, lab)
        print(path)
    elif a.cmd == "labels":
        if a.action == "export":
            out = a.out or X.exp_dir(a.target[0]) / "labels" / "sheet.csv"
            print(f"wrote {labels.export_sheet(a.target[0], out, a.sample)} rows to {out}")
        else:
            print(labels.agreement(labels.load_labels([Path(t) for t in a.target])).to_string(index=False))
    elif a.cmd == "warehouse":
        print(warehouse.build())


if __name__ == "__main__":
    main()
