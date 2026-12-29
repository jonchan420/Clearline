"""Typed, severity-labelled meaning perturbations with exact edit offsets.

The Meaning Lab in the app injects three hand-written errors. This module generalises it into a
library of operators so a benchmark can contain thousands of examples whose ground truth is
known by construction. Each operator proposes candidate edits in a candidate text; one is chosen
deterministically per (seed, base, operator), applied, and recorded with offsets in both the base
and the perturbed text so detection can be scored at the location of the error rather than by
"did the verifier flag anything at all".

Severity
  critical  changes what a reader must do, by when, how much, or whether they qualify
  major     drops or adds a condition, scope, step or claim the reader could act on
  none      meaning-preserving control edit (used to measure false alarms)

Synthetic errors are cleaner and easier to localise than naturally occurring Writer errors.
Report them separately; they are a stress test, not an estimate of real-world error rates.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Callable

from .textutil import DATE_RE, MONTHS, sentences

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


@dataclass
class Edit:
    start: int
    end: int
    replacement: str
    note: str


@dataclass
class Operator:
    name: str
    error_type: str
    severity: str
    kind: str  # replace | delete | insert
    propose: Callable[[str], list[Edit]]
    description: str

    @property
    def is_control(self) -> bool:
        return self.severity == "none"


@dataclass
class Perturbation:
    pert_id: str
    base_id: str
    operator: str
    error_type: str
    severity: str
    kind: str
    is_control: bool
    section: int
    old_text: str
    new_text: str
    base_start: int  # offsets in the base candidate joined with "\n\n"
    base_end: int
    new_start: int  # offsets in the perturbed candidate joined with "\n\n"
    new_end: int
    anchor: str  # base sentence containing the edit
    note: str
    sections: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _swap(pattern: str, mapping: dict[str, str], note: str, flags=0) -> Callable[[str], list[Edit]]:
    rx = re.compile(pattern, flags)

    def propose(text: str) -> list[Edit]:
        out = []
        for m in rx.finditer(text):
            key = m.group(0)
            repl = mapping.get(key) or mapping.get(key.lower())
            if repl is None:
                continue
            if key[:1].isupper():
                repl = repl[:1].upper() + repl[1:]
            out.append(Edit(m.start(), m.end(), repl, f"{note}: '{key}' → '{repl}'"))
        return out

    return propose


# ---------------------------------------------------------------- critical operators

_FULL_DATE = re.compile(rf"\b({MONTHS})\s+(\d{{1,2}})(st|nd|rd|th)?(,\s*(\d{{4}}))?\b")
_MONTH_YEAR = re.compile(rf"\b({MONTHS})\s+(\d{{4}})\b")
_SLASH_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")


def _date_shift(text: str) -> list[Edit]:
    out = []
    for m in _FULL_DATE.finditer(text):
        day = int(m.group(2))
        if not 1 <= day <= 31:
            continue
        new_day = day + 7 if day <= 21 else day - 7
        repl = f"{m.group(1)} {new_day}{m.group(3) or ''}{m.group(4) or ''}"
        out.append(Edit(m.start(), m.end(), repl, f"date shifted by a week: '{m.group(0)}' → '{repl}'"))
    for m in _MONTH_YEAR.finditer(text):
        repl = f"{m.group(1)} {int(m.group(2)) + 1}"
        out.append(Edit(m.start(), m.end(), repl, f"year shifted: '{m.group(0)}' → '{repl}'"))
    for m in _SLASH_DATE.finditer(text):
        month = int(m.group(1))
        repl = f"{month % 12 + 1}/{m.group(2)}/{m.group(3)}"
        out.append(Edit(m.start(), m.end(), repl, f"month shifted: '{m.group(0)}' → '{repl}'"))
    return out


_ID_CONTEXT = re.compile(
    r"(?:Form|line|Line|Chapter|Section|Publication|Pub\.|Part|Schedule|Title|Rule|Volume|Question|Example|"
    r"Sec\.|CFR|U\.S\.C\.|Law|No\.|Room|Suite|Step|page|Page|Box|Tier|tier|TTY:?|Appendix|GEN-|Form W-)\s*$"
)
_QUANTITY = re.compile(
    r"(?<![\w$.,/-])(\$\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?)(\s?%|\s+(?:percent|days?|weeks?|months?|years?|hours?|"
    r"minutes?|people|persons?|times|dollars|credits|children|members|semesters|quarters|business days))?(?![\w/-]|\.\d|,\d)"
)


def _scale_number(raw: str, rng_key: int) -> str | None:
    money = raw.startswith("$")
    digits = raw.replace("$", "").replace(",", "").strip()
    try:
        value = float(digits)
    except ValueError:
        return None
    if value == 0:
        return None
    if value < 13 and value == int(value):
        new = value + 1 if rng_key % 2 or value == 1 else value - 1
    else:
        factor = (0.5, 1.5, 2.0, 0.75)[rng_key % 4]
        new = value * factor
        if value == int(value):
            new = round(new) if new < 100 else round(new, -1 if new < 10000 else -2)
    if new == value:
        new = value + 1
    if "." in digits:
        decimals = len(digits.split(".")[1])
        body = f"{new:,.{decimals}f}" if "," in raw else f"{new:.{decimals}f}"
    else:
        body = f"{int(new):,}" if "," in raw or (money and new >= 1000) else str(int(new))
    return ("$" if money else "") + body


def _number_change(text: str) -> list[Edit]:
    out = []
    for m in _QUANTITY.finditer(text):
        token, unit = m.group(1), m.group(2)
        bare = token.replace("$", "").replace(",", "").strip()
        is_year = re.fullmatch(r"(19|20)\d\d", bare) is not None
        if is_year or _ID_CONTEXT.search(text[max(0, m.start() - 14) : m.start()]):
            continue
        if not token.startswith("$") and not unit:
            # Bare numbers are often identifiers; only keep obvious counts ("at least 90", "under 5").
            if not re.search(r"(?:at least|at most|up to|under|over|than|within|after|before|of|about|only)\s*$", text[max(0, m.start() - 12) : m.start()]):
                continue
        new = _scale_number(token, m.start())
        if new is None:
            continue
        out.append(Edit(m.start(1), m.end(1), new, f"quantity changed: '{token}' → '{new}'"))
    return out


_MODAL = _swap(
    r"\b(?:must(?! not)|may(?! not)|required to|is required|are required|shall)\b",
    {"must": "may", "may": "must", "required to": "allowed to", "is required": "is optional", "are required": "are optional", "shall": "may"},
    "obligation flipped",
)


def _modal_flip(text: str) -> list[Edit]:
    # "May" capitalised is usually the month.
    return [e for e in _MODAL(text) if text[e.start : e.end] != "May"]


_negation_drop = _swap(
    r"\b(?:do not|does not|did not|is not|are not|was not|were not|will not|cannot|can't|can’t|don't|don’t|doesn't|doesn’t|"
    r"won't|won’t|isn't|isn’t|aren't|aren’t|not more than|not less than|never|should not|must not|may not)\b",
    {
        "do not": "do", "does not": "does", "did not": "did", "is not": "is", "are not": "are", "was not": "was",
        "were not": "were", "will not": "will", "cannot": "can", "can't": "can", "can’t": "can", "don't": "do",
        "don’t": "do", "doesn't": "does", "doesn’t": "does", "won't": "will", "won’t": "will", "isn't": "is",
        "isn’t": "is", "aren't": "are", "aren’t": "are", "not more than": "more than", "not less than": "less than",
        "never": "always", "should not": "should", "must not": "must", "may not": "may",
    },
    "negation removed",
)

_EXCEPTION = re.compile(
    r"(,?\s*(?:\(\s*)?\b(?:unless|except(?: for| that| when| if)?|other than|excluding|but not)\b[^.;:)\n]*\)?)(?=[.;:\n]|$)",
    re.I,
)


def _exception_drop(text: str) -> list[Edit]:
    out = []
    for m in _EXCEPTION.finditer(text):
        span = m.group(1)
        if len(span.split()) < 2 or text[max(0, m.start() - 1) : m.start()] == "(":
            continue
        out.append(Edit(m.start(1), m.end(1), "", f"exception removed: '{span.strip()}'"))
    return out


_receipt_sent = _swap(
    r"\b(?:received|receive|receives|postmarked|mailed|sent|submitted)\b(?=\s+(?:\w+\s+){0,2}?(?:by|before|after|on or before|no later than|within|on time)\b)",
    {"received": "postmarked", "receive": "send", "receives": "sends", "postmarked": "received", "mailed": "received", "sent": "received", "submitted": "received"},
    "receipt/sending swapped",
)

_temporal_flip = _swap(
    r"\b(?:before|after|no later than|no earlier than|at least|at most|or more|or less|or older|or younger|more than|less than|"
    r"up to|or earlier|or later|prior to|within)\b",
    {
        "before": "after", "after": "before", "no later than": "no earlier than", "no earlier than": "no later than",
        "at least": "at most", "at most": "at least", "or more": "or less", "or less": "or more", "or older": "or younger",
        "or younger": "or older", "more than": "less than", "less than": "more than", "up to": "at least",
        "or earlier": "or later", "or later": "or earlier", "prior to": "after", "within": "after",
    },
    "time or threshold relation flipped",
    re.I,
)

# ---------------------------------------------------------------- major operators


def _condition_drop(text: str) -> list[Edit]:
    out = []
    for s, e, sent in sentences(text):
        m = re.match(r"(?:If|When|Unless|Only if|As long as|Provided that)\b[^,]{3,160},\s+", sent)
        if m and m.end() < len(sent) - 10:
            rest = sent[m.end() :]
            out.append(Edit(s, s + m.end() + 1, rest[:1].upper(), f"condition removed: '{m.group(0).strip()}'"))
    for m in re.finditer(r"\bonly\s+(?=if|when|after|for|to|in|the|a|one|1)\b", text):
        out.append(Edit(m.start(), m.end(), "", "restriction 'only' removed"))
    return out


_quantifier_change = _swap(
    r"\b(?:all|every|each|any|none of|always|whichever comes first|the full)\b",
    {
        "all": "some", "every": "some", "each": "one", "any": "one",
        "none of": "some of", "always": "sometimes", "whichever comes first": "whichever comes last", "the full": "a partial",
    },
    "scope changed",
)


def _and_or_swap(text: str) -> list[Edit]:
    out = []
    for m in re.finditer(r",\s+(and|or)\s+", text):
        word = m.group(1)
        repl = "or" if word == "and" else "and"
        out.append(Edit(m.start(1), m.end(1), repl, f"list connective '{word}' → '{repl}'"))
    for m in re.finditer(r"\b(and/or|and|or)\b(?=\s)", text):
        sent = next((x for x in sentences(text) if x[0] <= m.start() < x[1]), None)
        if sent and re.search(r"\b(?:must|need|required|if|qualify|eligible)\b", sent[2], re.I) and text[m.start() - 2 : m.start()] != ", ":
            word = m.group(1)
            repl = {"and": "or", "or": "and", "and/or": "and"}[word]
            out.append(Edit(m.start(), m.end(), repl, f"requirement connective '{word}' → '{repl}'"))
    return out


def _list_item_drop(text: str) -> list[Edit]:
    out = []
    lines = [(m.start(), m.end()) for m in re.finditer(r"(?m)^• .*$", text)]
    if len(lines) >= 3:
        for s, e in lines[1:]:  # keep the first bullet so the list survives
            out.append(Edit(s - 1, e, "", f"list item removed: '{text[s:e][:80]}'"))
    for m in re.finditer(r"([A-Za-z][A-Za-z\s'’-]{2,40}),\s+([A-Za-z][A-Za-z\s'’-]{2,40}),\s+(?:and|or)\s+", text):
        out.append(Edit(m.end(1), m.end(2), "", f"inline list item removed: '{m.group(2).strip()}'"))
    return out


_SIGNAL = re.compile(rf"\$|\d|{MONTHS}|\b(?:must|required|deadline|eligible|qualify|unless|except|only)\b", re.I)


def _sentence_drop(text: str) -> list[Edit]:
    out = []
    spans = sentences(text)
    for i, (s, e, sent) in enumerate(spans):
        if len(spans) < 2 or not _SIGNAL.search(sent) or sent.startswith("•"):
            continue
        end = spans[i + 1][0] if i + 1 < len(spans) else e
        start = s if i + 1 < len(spans) else max(0, spans[i - 1][1])
        out.append(Edit(start, end, "", f"sentence removed: '{sent[:100]}'"))
    return out


ADDITIONS = [
    "Most applicants are approved within two weeks.",
    "You can ask for an extension if you need more time.",
    "There is no penalty if your forms arrive late.",
    "Approval is guaranteed once you submit the form.",
    "You do not need to provide any documents.",
    "Benefits usually start the same day you apply.",
    "You can appeal any decision within one year.",
    "This rule does not apply to people over age 60.",
]


def _unsupported_addition(text: str) -> list[Edit]:
    low = text.lower()
    out = []
    for k, (s, e, sent) in enumerate(sentences(text)):
        # Insert only after a complete prose sentence, never after a heading, bullet or lead-in.
        if sent.startswith("•") or not sent.endswith(".") or len(sent.split()) < 5:
            continue
        nxt = text[e : e + 3]
        if nxt.startswith(("\n•", "\n\n•")):
            continue
        claim = ADDITIONS[int(hashlib.sha256(f"{k}:{sent}".encode()).hexdigest(), 16) % len(ADDITIONS)]
        topic = {"extension", "guaranteed", "appeal", "penalty", "60", "documents", "two weeks", "same day"}
        if any(t in claim.lower() and t in low for t in topic):
            continue
        out.append(Edit(e, e, " " + claim, f"unsupported claim added: '{claim}'"))
    return out


# ---------------------------------------------------------------- meaning-preserving controls

_contraction = _swap(
    r"\b(?:do not|does not|cannot|will not|you are|it is|is not|are not|don't|doesn't|can't|won't|you're|it's|isn't|aren't)\b",
    {
        "do not": "don't", "does not": "doesn't", "cannot": "can't", "will not": "won't", "you are": "you're",
        "it is": "it's", "is not": "isn't", "are not": "aren't", "don't": "do not", "doesn't": "does not",
        "can't": "cannot", "won't": "will not", "you're": "you are", "it's": "it is", "isn't": "is not", "aren't": "are not",
    },
    "contraction toggled",
)

_paraphrase = _swap(
    r"\b(?:in order to|for example|for instance|such as|However,|Also,|to make sure|help you|find out|approximately|"
    r"(?<!\ban )additional|as soon as possible|in addition to|prior to|a number of|is able to|are able to|obtain|assistance)\b",
    {
        "in order to": "to", "for example": "for instance", "for instance": "for example", "such as": "like",
        "however,": "But", "also,": "In addition,", "to make sure": "to ensure", "help you": "assist you",
        "find out": "learn", "approximately": "about", "additional": "more", "as soon as possible": "as early as you can",
        "in addition to": "besides", "prior to": "before", "a number of": "several", "is able to": "can",
        "are able to": "can", "obtain": "get", "assistance": "help",
    },
    "paraphrase",
)


def _date_reformat(text: str) -> list[Edit]:
    out = []
    for m in _FULL_DATE.finditer(text):
        if not m.group(5):
            continue
        month = m.group(1).rstrip(".")
        full = next((n for n in MONTH_NAMES if n.startswith(month[:3])), month)
        repl = f"{int(m.group(2))} {full} {m.group(5)}"
        out.append(Edit(m.start(), m.end(), repl, f"date reformatted: '{m.group(0)}' → '{repl}'"))
    return out


_WORDS = {"2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}


def _number_words(text: str) -> list[Edit]:
    out = []
    for m in re.finditer(r"(?<![\w$.,/(-])([2-9])(?=\s+(?:days?|weeks?|months?|years?|people|times|children|ways|steps|copies)\b)", text):
        repl = _WORDS[m.group(1)]
        out.append(Edit(m.start(), m.end(), repl, f"numeral spelled out: '{m.group(1)}' → '{repl}'"))
    return out


OPERATORS: dict[str, Operator] = {
    op.name: op
    for op in [
        Operator("date_shift", "date", "critical", "replace", _date_shift, "Move a date by a week (or a year by one)."),
        Operator("number_change", "number", "critical", "replace", _number_change, "Change an amount, count, duration or percentage."),
        Operator("modal_flip", "obligation", "critical", "replace", _modal_flip, "Swap must/may, required/optional."),
        Operator("negation_drop", "negation", "critical", "replace", _negation_drop, "Remove a negation (not, cannot, never)."),
        Operator("exception_drop", "exception", "critical", "delete", _exception_drop, "Delete an unless/except/other-than clause."),
        Operator("receipt_sent", "receipt_vs_sending", "critical", "replace", _receipt_sent, "Swap received/postmarked/sent."),
        Operator("temporal_flip", "timing_or_threshold", "critical", "replace", _temporal_flip, "Flip before/after, at least/at most, more/less than."),
        Operator("condition_drop", "condition", "major", "delete", _condition_drop, "Remove a leading if/when clause or 'only'."),
        Operator("quantifier_change", "scope", "major", "replace", _quantifier_change, "all→some, each→one, always→sometimes."),
        Operator("and_or_swap", "scope", "major", "replace", _and_or_swap, "Swap and/or in a list or requirement."),
        Operator("list_item_drop", "omission", "major", "delete", _list_item_drop, "Remove one item from a list."),
        Operator("sentence_drop", "omission", "major", "delete", _sentence_drop, "Remove a sentence that carries a fact."),
        Operator("unsupported_addition", "addition", "major", "insert", _unsupported_addition, "Insert a plausible claim absent from the source."),
        Operator("contraction", "control", "none", "replace", _contraction, "Toggle a contraction."),
        Operator("paraphrase", "control", "none", "replace", _paraphrase, "Meaning-preserving phrase substitution."),
        Operator("date_reformat", "control", "none", "replace", _date_reformat, "June 30, 2027 → 30 June 2027."),
        Operator("number_words", "control", "none", "replace", _number_words, "3 days → three days."),
    ]
}


def _rng(seed: int, *parts: str) -> random.Random:
    digest = hashlib.sha256(":".join([str(seed), *parts]).encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def _containing_sentence(text: str, pos: int) -> str:
    for s, e, sent in sentences(text):
        if s <= pos <= e:
            return sent
    return ""


def _anchor(text: str, edit: Edit) -> str:
    """The base sentence the edit touches; for a deletion, the first sentence of the deleted text."""
    old = text[edit.start : edit.end]
    pos = edit.start + (len(old) - len(old.lstrip(" \n•")))
    return _containing_sentence(text, pos) or text[max(0, edit.start - 80) : edit.end + 80]


def perturb(base_id: str, sections: list[dict], operator: Operator, seed: int = 0) -> Perturbation | None:
    """Apply one randomly chosen candidate edit of `operator` to a candidate document."""
    candidates: list[tuple[int, Edit]] = []
    for i, sec in enumerate(sections):
        candidates += [(i, e) for e in operator.propose(sec["text"])]
    if not candidates:
        return None
    rng = _rng(seed, base_id, operator.name)
    index, edit = candidates[rng.randrange(len(candidates))]
    text = sections[index]["text"]
    new_section = text[: edit.start] + edit.replacement + text[edit.end :]
    if not new_section.strip() or new_section == text:
        return None
    new_sections = [dict(s) for s in sections]
    new_sections[index]["text"] = new_section
    offset = sum(len(s["text"]) + 2 for s in sections[:index])
    return Perturbation(
        pert_id=f"{base_id}~{operator.name}~s{seed}",
        base_id=base_id,
        operator=operator.name,
        error_type=operator.error_type,
        severity=operator.severity,
        kind=operator.kind,
        is_control=operator.is_control,
        section=index,
        old_text=text[edit.start : edit.end],
        new_text=edit.replacement,
        base_start=offset + edit.start,
        base_end=offset + edit.end,
        new_start=offset + edit.start,
        new_end=offset + edit.start + len(edit.replacement),
        anchor=_anchor(text, edit),
        note=edit.note,
        sections=new_sections,
    )


def perturb_all(base_id: str, sections: list[dict], operators: list[str] | None = None, seed: int = 0) -> list[Perturbation]:
    names = operators or list(OPERATORS)
    out = []
    for name in names:
        p = perturb(base_id, sections, OPERATORS[name], seed)
        if p:
            out.append(p)
    return out


def source_as_candidate(text: str) -> list[dict]:
    """An identity 'rewrite' of the source: faithful by construction, so every flag is attributable."""
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [{"title": f"Part {i + 1}", "text": p} for i, p in enumerate(paras)]
