"""Markdown reports with figures. Every figure's numbers also appear as a table (the table view)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import ensemble, risk, score, writer_analysis  # noqa: E402
from .experiment import exp_dir, read_jsonl  # noqa: E402
from .stats import rate_table  # noqa: E402

# Reference data-viz palette (light): validated categorical order, ink and chrome tokens.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update(
    {
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 1, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    }
)


def _pct(x: float) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def _ci(lo: float, hi: float) -> str:
    return "" if any(v is None or math.isnan(v) for v in (lo, hi)) else f" ({100 * lo:.0f}–{100 * hi:.0f})"


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and math.isnan(v)) else str(v) for v in r.tolist()) + " |")
    return "\n".join(lines)


def _color_map(models: list[str]) -> dict[str, str]:
    return {m: SERIES[i % len(SERIES)] for i, m in enumerate(sorted(models))}


def _short(model: str) -> str:
    return model.split("/")[-1]


# ------------------------------------------------------------------ figures


def fig_recall_by_operator(rt: pd.DataFrame, path: Path, colors: dict[str, str]) -> None:
    ops = rt.groupby("operator")["rate"].mean().sort_values().index.tolist()
    models = sorted(rt["model"].unique())
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(ops) + 1.6))
    step = 0.7 / max(1, len(models))
    for k, m in enumerate(models):
        sub = rt[rt["model"] == m].set_index("operator").reindex(ops)
        y = np.arange(len(ops)) + (k - (len(models) - 1) / 2) * step
        ax.hlines(y, sub["boot_lo"], sub["boot_hi"], color=colors[m], linewidth=2, alpha=0.45)
        ax.scatter(sub["rate"], y, s=46, color=colors[m], edgecolor=SURFACE, linewidth=2, zorder=3, label=_short(m))
    ax.set_yticks(range(len(ops)), [o.replace("_", " ") for o in ops])
    ax.set_xlim(-0.02, 1.02)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Errors detected at their location (95% CI, resampling documents)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Verifier recall by error type")
    if len(models) > 1:
        ax.legend(loc="lower right", ncols=1 if len(models) < 4 else 2)
    else:
        ax.set_title(f"Verifier recall by error type: {_short(models[0])}")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_budget(curve: pd.DataFrame, path: Path, budget: float = 0.2) -> None:
    names = {"verifier_any_flag": "Review if Verifier flags", "verifier_flag_frac": "Verifier flag share", "logreg_cheap": "Logistic, no Verifier", "logreg_all": "Logistic, all features", "hgb_all": "Boosted trees, all features"}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, (s, g) in enumerate(curve.groupby("scorer", sort=False)):
        ax.plot(g["budget"], g["recall"], color=SERIES[i], label=names.get(s, s))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, label="Random order")
    ax.axvline(budget, color=MUTED, linewidth=1)
    ax.text(budget + 0.01, 0.03, f"{int(budget * 100)}% review budget", color=INK2, fontsize=9)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Share of outputs a human reviews (highest risk first)")
    ax.set_ylabel("Share of erroneous outputs caught")
    ax.set_title("Review queue: errors caught vs. review effort")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_conformal(valid: pd.DataFrame, alpha: float, ltt_alpha: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    ax = axes[0]
    ax.hist(valid["crc_test_miss_rate"], bins=20, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    ax.axvline(alpha, color=INK, linewidth=1)
    ax.axvline(valid["crc_test_miss_rate"].mean(), color=SERIES[1], linewidth=2)
    ax.set_title("CRC: missed errors on held-out documents")
    ax.set_xlabel(f"Miss rate per split (target mean ≤ {alpha:.0%}; orange = observed mean)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax = axes[1]
    ax.hist(valid["ltt_test_shipped_error_rate"], bins=20, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    ax.axvline(ltt_alpha, color=INK, linewidth=1)
    ax.set_title("LTT: auto-approved erroneous outputs")
    ax.set_xlabel(f"Share of all outputs per split (bound {ltt_alpha:.0%})")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for a in axes:
        a.set_ylabel("Splits")
        a.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_frontier(front: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    other = front[~front["pareto"]]
    best = front[front["pareto"]]
    ax.scatter(other["cost_per_doc_usd"] * 1000, other["union_recall"], s=40, color=AXIS, edgecolor=SURFACE, linewidth=2, label="Verifier combination")
    ax.plot(best["cost_per_doc_usd"] * 1000, best["union_recall"], color=SERIES[0], marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label="Cost–recall frontier")
    for _, r in best.iterrows():
        ax.annotate(" + ".join(_short(m) for m in r["models"].split(" + ")), (r["cost_per_doc_usd"] * 1000, r["union_recall"]), textcoords="offset points", xytext=(6, -12), fontsize=8, color=INK2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Verification cost per document (USD × 1,000)")
    ax.set_ylabel("Errors caught (review if any verifier flags)")
    ax.set_title("Combining verifiers: recall vs. cost")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ synthetic report


def synthetic_report(name: str, risk_model: str | None = None, prevalence: float = 0.25, alpha: float = 0.1, ltt_alpha: float = 0.05, delta: float = 0.1, n_boot: int = 1000) -> Path:
    d = exp_dir(name)
    out = d / "report"
    out.mkdir(exist_ok=True)
    cfg = json.loads((d / "config.json").read_text())
    scored = score.score_synthetic(name)
    scored.to_csv(out / "detections.csv", index=False)
    planned = scored[~scored["model"].str.startswith("stub/")]
    n_ok, n_all = int(planned["ok"].sum()), len(planned)
    # Only models with at least one finished call; an in-progress run reports what it has so far.
    models = sorted(scored.loc[scored["ok"], "model"].unique())
    llm_models = [m for m in models if not m.startswith(("rules/", "stub/"))]
    models = [m for m in models if not m.startswith("stub/")]
    pending = sorted(set(json.loads((d / "config.json").read_text())["verifier_models"]) - set(models))
    scored = scored[scored["model"].isin(models)]
    colors = _color_map(models)
    errors = scored[(scored["item_kind"] == "error") & scored["ok"]].copy()
    errors["detected"] = errors["detected"].astype(float)
    controls = scored[(scored["item_kind"] == "control") & scored["ok"]].copy()
    controls["detected"] = controls["detected"].astype(float)
    bases = read_jsonl(d / "bases.jsonl")

    summary = ensemble.model_summary(scored)
    by_op = rate_table(errors, ["model", "operator"], "detected", n_boot=n_boot)
    by_sev = rate_table(errors, ["model", "severity"], "detected", n_boot=n_boot)
    ctl = rate_table(controls, ["model", "operator"], "detected", n_boot=n_boot)
    for t, f in ((summary, "verifier_summary"), (by_op, "recall_by_operator"), (by_sev, "recall_by_severity"), (ctl, "control_false_alarms")):
        t.to_csv(out / f"{f}.csv", index=False)
    fig_recall_by_operator(by_op, out / "recall_by_operator.png", colors)

    lines = [
        f"# Meaning-preservation stress test: `{name}`",
        "",
        f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} from git commit `{cfg.get('git_commit')}`.",
        "",
        "## Setup",
        "",
        f"- **Candidates:** {len(bases)} {'identity copies of the source (faithful by construction)' if cfg['base'] == 'source' else 'Writer outputs from `' + cfg['base'][4:] + '`'} "
        f"from {len({b['doc_id'] for b in bases})} public federal documents in {len({b['domain'] for b in bases})} domains.",
        f"- **Perturbations:** {cfg['n_perturbations']} edits from {len(cfg['operators'])} operators (seeds {cfg['seeds']}); "
        f"{errors['item_id'].nunique()} meaning errors and {controls['item_id'].nunique()} meaning-preserving controls were verified.",
        f"- **Verifiers:** {', '.join(f'`{m}`' for m in models)}." + (f" Not yet run: {', '.join(f'`{m}`' for m in pending)}." if pending else ""),
        f"- **Progress:** {n_ok} of {n_all} planned verifications finished." if n_ok < n_all else "- **Progress:** all planned verifications finished.",
        "- **Detection** means the Verifier flagged a fact *at the location of the edit*, and had not already flagged that location in the unedited copy. "
        "**Any flag** is the looser document-level rate. Intervals are 95% cluster-bootstrap CIs that resample whole source documents.",
        "",
        "These are deliberately inserted errors. They are a stress test of the Verifier, not an estimate of how often real rewrites go wrong.",
        "",
        "## Verifier summary",
        "",
    ]
    tbl = summary.assign(
        **{
            "Errors detected": summary["recall_localized"].map(_pct),
            "Any flag on erroneous copy": summary["recall_any_flag"].map(_pct),
            "False alarm on controls": summary["control_false_alarm"].map(_pct),
            "Flags on faithful copy": summary["base_flag_rate"].map(_pct),
            "Call/schema failures": summary["schema_or_call_failure"].map(_pct),
            "Mean cost": summary["mean_cost_usd"].map(lambda c: "—" if pd.isna(c) else f"${c:.4f}"),
            "Median latency": summary["p50_latency_s"].map(lambda s: "—" if pd.isna(s) else f"{s:.1f}s"),
        }
    )[["model", "Errors detected", "Any flag on erroneous copy", "False alarm on controls", "Flags on faithful copy", "Call/schema failures", "Mean cost", "Median latency"]]
    lines += [_md(tbl), "", "![Recall by error type](recall_by_operator.png)", "", "### Detection by severity", ""]
    sev = by_sev.assign(rate=lambda t: [f"{_pct(r)}{_ci(lo, hi)}" for r, lo, hi in zip(t["rate"], t["boot_lo"], t["boot_hi"])]).pivot(index="severity", columns="model", values="rate").reset_index()
    lines += [_md(sev), "", "### Detection by error type", ""]
    op = by_op.assign(rate=lambda t: [f"{_pct(r)}{_ci(lo, hi)} n={n}" for r, lo, hi, n in zip(t["rate"], t["boot_lo"], t["boot_hi"], t["n"])]).pivot(index="operator", columns="model", values="rate").reset_index()
    lines += [_md(op), "", "### False alarms on meaning-preserving edits", ""]
    c = ctl.assign(rate=lambda t: [f"{_pct(r)} (n={n})" for r, n in zip(t["rate"], t["n"])]).pivot(index="operator", columns="model", values="rate").reset_index()
    lines += [_md(c), ""]

    if len(models) >= 2:
        corr = ensemble.miss_correlation(scored)
        front = ensemble.subset_frontier(scored)
        corr.to_csv(out / "miss_correlation.csv", index=False)
        front.to_csv(out / "verifier_subsets.csv", index=False)
        fig_frontier(front, out / "verifier_frontier.png")
        lines += [
            "## Do verifiers miss the same errors?",
            "",
            "If misses were independent, reviewing whatever any verifier flags would catch `1 − Π miss rate` of errors. "
            "Lift above 1 means model B is more likely to miss an error that model A also missed.",
            "",
            _md(corr.assign(**{c: corr[c].map(lambda v: f"{v:.2f}") for c in ("p_miss_b", "p_miss_b_given_a", "lift", "phi")})),
            "",
            "![Verifier combinations](verifier_frontier.png)",
            "",
            _md(front.assign(**{"union_recall": front["union_recall"].map(_pct), "independence_recall": front["independence_recall"].map(_pct), "control_false_alarm": front["control_false_alarm"].map(_pct), "base_any_flag": front["base_any_flag"].map(_pct), "cost_per_doc_usd": front["cost_per_doc_usd"].map(lambda v: f"${v:.4f}")})),
            "",
        ]

    rm = risk_model or (llm_models[0] if llm_models else models[0])
    data = risk.synthetic_dataset(name, rm)
    # Out-of-fold models need both classes in every fold; wait for enough finished items.
    if not data.empty and min((data["y"] == 1).sum(), (data["y"] == 0).sum()) >= 20 and data["doc_id"].nunique() >= 10:
        bal = risk.rebalance(data, prevalence)
        oof = risk.oof_scores(bal)
        comp = risk.compare_scorers(oof, n_boot=min(n_boot, 300))
        curve = risk.budget_curve(oof)
        coefs = risk.coefficients(bal)
        oof.to_csv(out / "risk_oof_scores.csv", index=False)
        comp.to_csv(out / "risk_scorers.csv", index=False)
        coefs.to_csv(out / "risk_coefficients.csv", index=False)
        fig_budget(curve, out / "review_budget.png")
        best = comp.sort_values("auroc", ascending=False).iloc[0]["scorer"]
        valid = risk.conformal_validity(oof, best, alpha=alpha, ltt_alpha=ltt_alpha, delta=delta)
        cs = risk.conformal_summary(valid, alpha, ltt_alpha, delta)
        valid.to_csv(out / "conformal_splits.csv", index=False)
        fig_conformal(valid, alpha, ltt_alpha, out / "conformal_validity.png")
        rule = risk.conformal_validity(oof, "verifier_any_flag", alpha=alpha, ltt_alpha=ltt_alpha, delta=delta)
        rs = risk.conformal_summary(rule, alpha, ltt_alpha, delta)
        lines += [
            f"## Risk-ranked review queue (Verifier: `{rm}`)",
            "",
            f"Outputs: {len(bal)} ({int(bal['y'].sum())} with an inserted error). Errors were subsampled to a {prevalence:.0%} prevalence so that review budgets are meaningful; "
            "every model is scored out-of-fold with folds split by source document.",
            "",
            _md(
                comp.assign(
                    **{
                        "AUROC": [f"{a:.3f} ({lo:.3f}–{hi:.3f})" for a, lo, hi in zip(comp["auroc"], comp["auroc_lo"], comp["auroc_hi"])],
                        "Caught at 20% review": [f"{_pct(a)}{_ci(lo, hi)}" for a, lo, hi in zip(comp["recall@20%"], comp["recall@20%_lo"], comp["recall@20%_hi"])],
                        "Review needed for 90% caught": comp["review_rate_for_90%_recall"].map(_pct),
                        "Avg. precision": comp["avg_precision"].map(lambda v: f"{v:.3f}"),
                    }
                )[["scorer", "AUROC", "Avg. precision", "Caught at 20% review", "Review needed for 90% caught"]]
            ),
            "",
            "![Review budget curves](review_budget.png)",
            "",
            "Largest standardized logistic-regression coefficients (all features):",
            "",
            _md(coefs.head(10).assign(std_coef=lambda t: t["std_coef"].map(lambda v: f"{v:+.2f}"))),
            "",
            f"## Calibrated review thresholds (scorer: `{best}`)",
            "",
            f"Over {cs['repeats']} random 50/50 splits by document (calibrate on one half, measure on the other):",
            "",
            _md(
                pd.DataFrame(
                    [
                        {"Rule": f"CRC, target miss rate ≤ {alpha:.0%}", "Observed": f"mean miss rate {_pct(cs['crc_mean_test_miss_rate'])}", "Workload": f"reviews {_pct(cs['crc_mean_review_rate'])} of outputs", "Same rule on 'any flag'": f"miss {_pct(rs['crc_mean_test_miss_rate'])}, reviews {_pct(rs['crc_mean_review_rate'])}"},
                        {"Rule": f"LTT per output, P(shipped error > {ltt_alpha:.0%}) ≤ {delta:.0%}", "Observed": f"bound exceeded in {_pct(cs['ltt_violation_rate'])} of splits", "Workload": f"auto-approves {_pct(cs['ltt_mean_auto_approve_rate'])}", "Same rule on 'any flag'": f"exceeded {_pct(rs['ltt_violation_rate'])}, approves {_pct(rs['ltt_mean_auto_approve_rate'])}"},
                        {"Rule": "LTT per document (documents exchangeable)", "Observed": f"bound exceeded in {_pct(cs['ltt_doc_violation_rate'])} of splits", "Workload": f"auto-approves {_pct(cs['ltt_doc_mean_auto_approve_rate'])}", "Same rule on 'any flag'": f"exceeded {_pct(rs['ltt_doc_violation_rate'])}, approves {_pct(rs['ltt_doc_mean_auto_approve_rate'])}"},
                    ]
                )
            ),
            "",
            "![Conformal validity](conformal_validity.png)",
            "",
            "Outputs from the same document are correlated, so per-output guarantees can be optimistic; the per-document version is valid under weaker assumptions "
            "but needs many more documents before it can approve anything at a strict bound.",
            "",
        ]
    lines += [
        "## Limitations",
        "",
        "- Inserted errors are cleaner than real Writer errors and the rules baseline was designed with them in mind; never compare it to an LLM on this set alone.",
        "- Location matching is heuristic (quote overlap and word overlap); `detections.csv` keeps the matched fact id for audit.",
        "- Model judgments can share failure modes; recall here is not proof of semantic equivalence.",
        "- The code checks and readability estimate are English-only.",
    ]
    path = out / "README.md"
    path.write_text("\n".join(lines) + "\n")
    return path


# ------------------------------------------------------------------ writer report


def fig_writer(cond: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for i, (variant, g) in enumerate(cond.groupby("variant")):
        g = g.sort_values("grade")
        x = g["grade"] + (i - 0.5) * 0.12
        axes[0].errorbar(x, g["achieved_grade"], yerr=[g["achieved_grade"] - g["achieved_grade_lo"], g["achieved_grade_hi"] - g["achieved_grade"]], fmt="o", color=SERIES[i], markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, elinewidth=2, label=variant)
        axes[1].errorbar(x, g["any_flag"], yerr=[g["any_flag"] - g["any_flag_lo"], g["any_flag_hi"] - g["any_flag"]], fmt="o", color=SERIES[i], markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, elinewidth=2, label=variant)
    lim = [cond["grade"].min() - 0.5, cond["grade"].max() + 0.5]
    axes[0].plot(lim, lim, color=AXIS, linewidth=1)
    axes[0].set_title("Achieved vs. target reading grade")
    axes[0].set_xlabel("Target grade")
    axes[0].set_ylabel("Estimated grade (Flesch–Kincaid)")
    axes[1].set_title("Outputs with any Verifier flag")
    axes[1].set_xlabel("Target grade")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for a in axes:
        a.set_xticks(sorted(cond["grade"].unique()))
        a.grid(axis="x", visible=False)
    axes[1].legend(title="Writer prompt", loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def writer_report(name: str, labels: dict | None = None, n_boot: int = 1000) -> Path:
    d = exp_dir(name)
    out_dir = d / "report"
    out_dir.mkdir(exist_ok=True)
    out, facts = writer_analysis.outputs(name, labels)
    if out.empty:
        raise SystemExit("No verified Writer outputs yet. Run the Writer jobs, then `verify-writer`, then the runner again.")
    out.to_csv(out_dir / "writer_outputs.csv", index=False)
    lines = [f"# Simplicity–accuracy tradeoff: `{name}`", ""]
    for verifier, g in out.groupby("verifier"):
        cond = writer_analysis.condition_table(g, n_boot=n_boot)
        cats = writer_analysis.category_rates(facts[facts["verifier"] == verifier])
        cond.to_csv(out_dir / f"conditions__{_short(verifier)}.csv", index=False)
        cats.to_csv(out_dir / f"categories__{_short(verifier)}.csv", index=False)
        fig = f"writer__{_short(verifier)}.png"
        fig_writer(cond, out_dir / fig)
        lines += [f"## Verifier `{verifier}`", "", f"![Writer conditions]({fig})", ""]
        lines += [
            _md(
                cond.assign(
                    **{
                        "Achieved grade": [f"{a:.1f} ({lo:.1f}–{hi:.1f})" for a, lo, hi in zip(cond["achieved_grade"], cond["achieved_grade_lo"], cond["achieved_grade_hi"])],
                        "Met target": cond["met_target"].map(_pct),
                        "Any flag": [f"{_pct(a)}{_ci(lo, hi)}" for a, lo, hi in zip(cond["any_flag"], cond["any_flag_lo"], cond["any_flag_hi"])],
                        "Flags per output": cond["n_flagged"].map(lambda v: f"{v:.2f}"),
                        "Numbers lost": cond["numbers_lost"].map(lambda v: f"{v:.2f}"),
                        "Length ratio": cond["length_ratio"].map(lambda v: f"{v:.2f}"),
                    }
                )[["variant", "grade", "n", "Achieved grade", "Met target", "Any flag", "Flags per output", "Numbers lost", "Length ratio"]]
            ),
            "",
            "Flag rate by fact category:",
            "",
            _md(cats.assign(flagged_rate=cats["flagged_rate"].map(_pct)).pivot(index=["variant", "grade"], columns="category", values="flagged_rate").reset_index()),
            "",
        ]
        variants = sorted(g["variant"].unique())
        if len(variants) == 2:
            lines += ["Paired differences (second prompt minus first, same excerpts, 95% document-bootstrap CI):", ""]
            rows = []
            for grade in sorted(g["grade"].unique()):
                for col in ("any_flag", "achieved_grade", "numbers_lost"):
                    r = writer_analysis.paired_difference(g, col, {"variant": variants[0], "grade": grade}, {"variant": variants[1], "grade": grade})
                    rows.append({"grade": grade, "metric": col, "difference": f"{r['diff']:+.3f} ({r['lo']:+.3f} to {r['hi']:+.3f})", "pairs": r["n_pairs"]})
            lines += [_md(pd.DataFrame(rows)), ""]
    lines += ["Verifier flags are model judgments, not ground truth; human labels (see `labels`) are needed for error rates."]
    path = out_dir / "README.md"
    path.write_text("\n".join(lines) + "\n")
    return path
