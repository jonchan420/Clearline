import math

import numpy as np
import pytest

from simplify_eval import baseline_verifier, perturb as P, risk, score
from simplify_eval.experiment import check_evidence
from simplify_eval.textutil import reading_grade, sentences

# Values computed by readingGrade in lib/clearline.ts (Node), so Python and the app agree.
JS_GRADES = [
    ("Use this form to apply free for federal and state student grants, work-study, and loans. Or apply free online at fafsa.gov.", 4.8),
    ("The FPS must receive a student’s online FAFSA information by June 30, 2027. A paper FAFSA form must be legible and mailed.", 6.5),
    ("Short words. Big dog ran.", 0.0),
    ("Notwithstanding the aforementioned considerations, applicants demonstrating extraordinary circumstances are encouraged to communicate.", 27.4),
]

DOC = (
    "You must submit the form by June 30, 2027. We must receive it no later than that date.\n\n"
    "If you do not have an SSN, leave the field blank, unless you have an ITIN. "
    "You may need to complete additional forms, such as a W-2, a 1099, or a tax transcript.\n\n"
    "• Bring each of these documents:\n• Proof of identity\n• Proof of income\n• Proof of address"
)


@pytest.mark.parametrize("text,expected", JS_GRADES)
def test_reading_grade_matches_app(text, expected):
    assert reading_grade(text) == expected


def test_sentences_never_merge_lines():
    spans = sentences("Heading without period\n\nFirst. Second!\n• bullet")
    assert [s for _, _, s in spans] == ["Heading without period", "First.", "Second!", "• bullet"]


@pytest.mark.parametrize("name", list(P.OPERATORS))
def test_operator_offsets_are_exact(name):
    secs = P.source_as_candidate(DOC)
    p = P.perturb("doc", secs, P.OPERATORS[name], seed=0)
    if p is None:
        pytest.skip(f"{name} has no candidate in the fixture")
    base = "\n\n".join(s["text"] for s in secs)
    new = "\n\n".join(s["text"] for s in p.sections)
    assert base[p.base_start : p.base_end] == p.old_text
    assert new[p.new_start : p.new_end] == p.new_text
    assert base[: p.base_start] + p.new_text + base[p.base_end :] == new
    assert new != base


def test_core_operators_make_the_intended_change():
    secs = P.source_as_candidate(DOC)
    get = lambda name: P.perturb("doc", secs, P.OPERATORS[name], seed=0)  # noqa: E731
    assert "June 30, 2027" in get("date_shift").old_text
    assert {get("modal_flip").old_text, get("modal_flip").new_text} == {"must", "may"}
    assert get("exception_drop").old_text.strip().startswith(", unless")
    assert get("receipt_sent").old_text == "receive"
    assert get("temporal_flip").new_text == "no earlier than"


def test_perturbation_is_deterministic():
    secs = P.source_as_candidate(DOC)
    a = P.perturb_all("doc", secs, seed=3)
    b = P.perturb_all("doc", secs, seed=3)
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]


def test_baseline_flags_nothing_on_identity_and_catches_a_date_change():
    secs = P.source_as_candidate(DOC)
    clean = baseline_verifier.verify(DOC, secs)
    assert all(f["status"] == "matched" for f in clean["facts"])
    p = P.perturb("doc", secs, P.OPERATORS["date_shift"], seed=0)
    out = "\n\n".join(s["text"] for s in p.sections)
    facts = check_evidence(baseline_verifier.verify(DOC, p.sections)["facts"], DOC, out)
    hit, why = score.localize(p.to_dict(), facts, out, "new")
    assert hit and why.startswith("output:")


def test_localize_ignores_flags_elsewhere():
    secs = P.source_as_candidate(DOC)
    p = P.perturb("doc", secs, P.OPERATORS["date_shift"], seed=0).to_dict()
    out = "\n\n".join(s["text"] for s in p["sections"])
    elsewhere = [{"id": "F1", "status": "changed", "sourceQuote": "Proof of income", "outputQuote": "Proof of income"}]
    assert score.localize(p, elsewhere, out, "new") == (False, "")


def test_check_evidence_downgrades_invented_quotes():
    f = {"status": "matched", "sourceQuote": "not in source", "outputQuote": "x", "explanation": ""}
    assert check_evidence([f], "source text", "x")[0]["status"] == "uncertain"


def test_recall_at_budget_breaks_ties_in_expectation():
    scores = np.array([1, 1, 1, 1, 0, 0], float)
    y = np.array([1, 0, 1, 0, 1, 0])
    # top 2 of 6 come from a 4-way tie holding 2 positives: expected 1 of 3 positives
    assert risk.recall_at_budget(scores, y, 2 / 6) == pytest.approx(1 / 3)
    assert risk.recall_at_budget(scores, y, 1.0) == pytest.approx(1.0)


def test_crc_threshold_bounds_calibration_misses():
    pos = np.arange(1, 100, dtype=float)
    lam = risk.crc_threshold(pos, alpha=0.1)
    assert (pos < lam).sum() <= math.floor(0.1 * (len(pos) + 1) - 1)
    assert risk.crc_threshold(np.array([0.5, 0.6]), alpha=0.1) == -math.inf  # too few to skip anything


def test_ltt_threshold_never_approves_when_errors_are_common():
    rng = np.random.default_rng(0)
    scores = rng.random(500)
    y = (rng.random(500) < 0.5).astype(int)  # scores carry no signal
    lam = risk.ltt_threshold(scores, y, alpha=0.02, delta=0.1)
    assert ((scores < lam) & (y == 1)).mean() <= 0.02


def test_balanced_subset_spreads_documents_and_operators():
    from simplify_eval.experiment import _balanced_subset

    bases = [{"base_id": f"d{d}-e{e}", "doc_id": f"d{d}"} for d in range(6) for e in range(2)]
    ops = ["a", "b", "c", "d"]
    perts = [{"base_id": b["base_id"], "operator": op} for b in bases for op in ops]
    kept_bases, kept = _balanced_subset(bases, perts, one_per_doc=True, ops_per_base=2, seed=0)
    assert len(kept_bases) == 6 and len({b["doc_id"] for b in kept_bases}) == 6
    counts = [sum(p["operator"] == op for p in kept) for op in ops]
    assert sum(counts) == 12 and max(counts) - min(counts) <= 1
