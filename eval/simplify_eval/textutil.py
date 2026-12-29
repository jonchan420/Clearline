"""Text helpers shared by the corpus builder, perturbation engine, baseline verifier and features.

`reading_grade` is a line-for-line port of `readingGrade` in lib/clearline.ts so that
grade numbers reported here match what the app shows. tests/test_textutil.py checks parity.
"""

from __future__ import annotations

import math
import re

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan\\.?|Feb\\.?|Mar\\.?|Apr\\.?|Jun\\.?|Jul\\.?|Aug\\.?|Sept?\\.?|Oct\\.?|Nov\\.?|Dec\\.?"
)
DATE_RE = re.compile(
    rf"\b(?:(?:{MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*\d{{4}})?|(?:{MONTHS})\s+\d{{4}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}})\b"
)
MONEY_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion))?")
NUMBER_RE = re.compile(r"(?<![\w$])\d[\d,]*(?:\.\d+)?%?")
NEGATION_RE = re.compile(r"\b(?:not|never|no|none|cannot|without|neither|nor)\b|n't\b", re.I)
CONDITION_RE = re.compile(r"\b(?:if|unless|only|except|when|whether|provided that|as long as|in order to)\b", re.I)
EXCEPTION_RE = re.compile(r"\b(?:unless|except|other than|excluding|but not)\b", re.I)
MUST_RE = re.compile(r"\b(?:must|required|shall|have to|has to|need to|needs to)\b", re.I)
MAY_RE = re.compile(r"\b(?:may|can|could|might|optional|allowed to)\b", re.I)
TEMPORAL_RE = re.compile(r"\b(?:before|after|by|within|no later than|no earlier than|at least|at most|until)\b", re.I)
RECEIPT_RE = re.compile(r"\b(?:receive[sd]?|receipt|postmarked|sent|send|mailed|submit(?:ted)?)\b", re.I)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’-]*")
SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+(?=\s|$)|$)")


def reading_grade(text: str) -> float:
    """Flesch–Kincaid grade estimate identical to the app's `readingGrade`."""
    tokens = re.findall(r"[a-z]+", text.lower())
    sentences = max(1, len(re.findall(r"[.!?]+(?:\s|$)", text.replace("fafsa.gov", "fafsa"))))
    syllables = 0
    for w in tokens:
        stem = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w, count=1)
        syllables += max(1, len(re.findall(r"[aeiouy]{1,2}", stem)))
    raw = 0.39 * len(tokens) / sentences + 11.8 * syllables / max(1, len(tokens)) - 15.59
    # JavaScript Math.round rounds halves toward +infinity; Python's round() does not.
    return max(0.0, math.floor(raw * 10 + 0.5) / 10)


def sentences(text: str) -> list[tuple[int, int, str]]:
    """Split into (start, end, sentence) spans. Lines (headings, bullets, paragraphs) never merge;
    within a line, split after terminal punctuation. Abbreviation-naive; fine for plain prose."""
    out = []
    for line in re.finditer(r"[^\n]+", text):
        for m in SENTENCE_RE.finditer(line.group(0)):
            s = m.group(0)
            lead = len(s) - len(s.lstrip())
            body = s.strip()
            if body:
                start = line.start() + m.start() + lead
                out.append((start, start + len(body), body))
    return out


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def normalize_number(token: str) -> str:
    return token.replace(",", "").replace("$", "").replace(" ", "").rstrip(".")


def numbers(text: str) -> set[str]:
    """Numeric facts (amounts, counts, years, days) normalised for set comparison."""
    found = {normalize_number(m.group(0)) for m in MONEY_RE.finditer(text)}
    found |= {normalize_number(m.group(0)) for m in NUMBER_RE.finditer(text)}
    return {n for n in found if n}


def jaccard(a: str, b: str) -> float:
    sa, sb = set(words(a)), set(words(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def signal_counts(text: str) -> dict[str, int]:
    return {
        "dates": len(DATE_RE.findall(text)),
        "money": len(MONEY_RE.findall(text)),
        "numbers": len(NUMBER_RE.findall(text)),
        "negations": len(NEGATION_RE.findall(text)),
        "conditions": len(CONDITION_RE.findall(text)),
        "exceptions": len(EXCEPTION_RE.findall(text)),
        "must": len(MUST_RE.findall(text)),
        "may": len(MAY_RE.findall(text)),
        "temporal": len(TEMPORAL_RE.findall(text)),
    }
