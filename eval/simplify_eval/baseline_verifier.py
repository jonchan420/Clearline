"""A transparent, non-LLM verifier used as a floor for the LLM Verifier.

Each source sentence is a "fact". It is aligned to the most similar candidate sentence by word
overlap, then checked for differences in numbers, negation, obligation (must/may), timing
relations, receipt/sending wording and exception clauses. Candidate sentences that align to no
source sentence are reported as possible unsupported additions.

Output matches the app's verification schema (facts with status matched/changed/missing/uncertain)
so the same scorer can evaluate it. It is designed for English and is deliberately simple: it is
strong on surface edits and weak on real paraphrase, which is exactly the contrast worth measuring.
"""

from __future__ import annotations

import re

from .textutil import (
    DATE_RE,
    EXCEPTION_RE,
    MAY_RE,
    MUST_RE,
    NEGATION_RE,
    jaccard,
    numbers,
    sentences,
)

MODEL_ID = "rules/baseline-v1"
MISSING_BELOW = 0.30
ADDITION_BELOW = 0.25
_TIMING = re.compile(
    r"\b(?:before|after|no later than|no earlier than|at least|at most|or more|or less|more than|less than|up to|within|"
    r"or older|or younger|prior to)\b",
    re.I,
)
_RECEIPT = re.compile(r"\b(?:receive[sd]?|postmarked|mailed|sent|send|submitted)\b", re.I)
_QUANT = re.compile(r"\b(?:all|every|each|any|some|one|always|sometimes|only)\b", re.I)


def _category(sent: str) -> str:
    if DATE_RE.search(sent) or re.search(r"\bdeadline\b", sent, re.I):
        return "deadline"
    if re.search(r"\$|\d", sent):
        return "number"
    if re.search(r"\b(?:if|unless|only|except|eligible|qualify)\b", sent, re.I):
        return "condition"
    return "instruction"


def _bag(rx: re.Pattern, s: str) -> list[str]:
    return sorted(m.group(0).lower() for m in rx.finditer(s))


def _differences(src: str, out: str) -> list[str]:
    diffs = []
    if numbers(src) != numbers(out):
        diffs.append(f"numbers differ ({sorted(numbers(src) ^ numbers(out))[:4]})")
    if len(NEGATION_RE.findall(src)) != len(NEGATION_RE.findall(out)):
        diffs.append("negation count differs")
    if bool(MUST_RE.search(src)) != bool(MUST_RE.search(out)) or bool(MAY_RE.search(src)) != bool(MAY_RE.search(out)):
        diffs.append("obligation wording differs")
    if _bag(_TIMING, src) != _bag(_TIMING, out):
        diffs.append("timing/threshold wording differs")
    if _bag(_RECEIPT, src) != _bag(_RECEIPT, out):
        diffs.append("receipt/sending wording differs")
    if len(EXCEPTION_RE.findall(src)) > len(EXCEPTION_RE.findall(out)):
        diffs.append("exception clause missing")
    if _bag(_QUANT, src) != _bag(_QUANT, out):
        diffs.append("quantifier differs")
    return diffs


def verify(source: str, sections: list[dict]) -> dict:
    output = "\n\n".join(s["text"] for s in sections)
    src_paras = [p for p in re.split(r"\n\s*\n", source) if p.strip()]
    out_sents = [t for _, _, t in sentences(output)]
    facts = []
    used: set[int] = set()
    for p_index, para in enumerate(src_paras):
        for _, _, sent in sentences(para):
            scores = [jaccard(sent, o) for o in out_sents]
            best = max(range(len(scores)), key=scores.__getitem__) if scores else -1
            sim = scores[best] if best >= 0 else 0.0
            if sim < MISSING_BELOW:
                status, quote, why = "missing", "", f"No candidate sentence overlaps this source sentence (best word overlap {sim:.2f})."
            else:
                used.add(best)
                diffs = _differences(sent, out_sents[best])
                quote = out_sents[best]
                status = "changed" if diffs else "matched"
                why = "; ".join(diffs) if diffs else f"Aligned sentence keeps numbers, negation, obligation and timing words (overlap {sim:.2f})."
            facts.append(
                {
                    "category": _category(sent),
                    "label": sent[:120],
                    "sourceQuote": sent,
                    "outputQuote": quote,
                    "status": status,
                    "explanation": why,
                    "section": p_index,
                }
            )
    for k, o in enumerate(out_sents):
        if k in used:
            continue
        best = max((jaccard(o, s) for p in src_paras for _, _, s in sentences(p)), default=0.0)
        if best < ADDITION_BELOW:
            facts.append(
                {
                    "category": "instruction",
                    "label": "Possible unsupported addition",
                    "sourceQuote": "",
                    "outputQuote": o,
                    "status": "uncertain",
                    "explanation": f"This candidate sentence matches no source sentence (best overlap {best:.2f}).",
                    "section": 0,
                }
            )
    for i, f in enumerate(facts):
        f["id"] = f"F{i + 1:02d}"
    return {"facts": facts, "notes": ["Rules baseline: sentence alignment plus surface checks. Not an LLM judgment."]}
