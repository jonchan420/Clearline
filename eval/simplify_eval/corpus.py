"""Benchmark corpus: public-domain U.S. federal guidance excerpts.

Works of the U.S. federal government are not subject to copyright (17 U.S.C. § 105), so the
excerpts can be redistributed with the benchmark. Each excerpt keeps its URL and retrieval date.

`build` fetches the pages listed in data/corpus/sources.json, extracts paragraph and list
blocks from the main content, and proposes contiguous excerpts dense in checkable facts
(dates, amounts, conditions, obligations). A person should still skim the candidates;
`drop` in sources.json removes excerpt ids rejected during that review.
"""

from __future__ import annotations

import html
import json
import re
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

from .textutil import jaccard, signal_counts, words

USER_AGENT = "Mozilla/5.0 (research benchmark; Clearline meaning-preservation study)"
MIN_CHARS, MAX_CHARS = 280, 1400
DOMAINS = ("financial_aid", "public_benefits", "housing", "health_coverage", "taxes")


@dataclass
class Excerpt:
    excerpt_id: str
    doc_id: str
    domain: str
    agency: str
    title: str
    url: str
    retrieved: str
    text: str
    license: str = "U.S. federal government work (17 U.S.C. § 105)"


class _BlockParser(HTMLParser):
    """Collect visible <p>/<li>/<h*> text, skipping nav, header, footer, scripts and forms."""

    SKIP = {"script", "style", "nav", "header", "footer", "noscript", "form", "svg", "aside", "select"}
    BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "dd", "dt", "td"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.stack: list[str] = []
        self.blocks: list[tuple[str, str]] = []
        self.buf: list[str] = []
        self.current: str | None = None
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        hidden = "hidden" in a or a.get("aria-hidden") == "true" or "breadcrumb" in (a.get("class") or "")
        if tag in self.SKIP or (hidden and tag in {"div", "section", "ul", "ol"}):
            self.skip_depth += 1
            self.stack.append("__skip__")
            return
        self.stack.append(tag)
        if tag in {"ul", "ol"} and self.skip_depth == 0:
            self._flush()
            self.blocks.append(("list_break", ""))
        if tag == "title":
            self._in_title = True
        if tag in self.BLOCK and self.skip_depth == 0:
            self._flush()
            self.current = tag
        if tag == "br":
            self.buf.append(" ")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        while self.stack:
            top = self.stack.pop()
            if top == "__skip__":
                self.skip_depth -= 1
                if tag in self.SKIP or tag in {"div", "section", "ul", "ol"}:
                    break
                continue
            if top == tag:
                break
        if tag in self.BLOCK:
            self._flush()
        if tag in {"ul", "ol"} and self.skip_depth == 0:
            self._flush()
            self.blocks.append(("list_break", ""))

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self.skip_depth == 0 and self.current:
            self.buf.append(data)

    def _flush(self):
        text = re.sub(r"\s+", " ", re.sub(r"[\u200b-\u200d\u2060\ufeff\u00ad]", "", "".join(self.buf))).strip()
        if self.current and text:
            self.blocks.append((self.current, text))
        self.buf, self.current = [], None


def fetch(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https allowlist
        charset = resp.headers.get_content_charset() or "utf-8"
        return resp.read().decode(charset, errors="replace")


def blocks_from_html(page: str) -> tuple[str, list[tuple[str, str]]]:
    parser = _BlockParser()
    parser.feed(page)
    parser.close()
    title = html.unescape(re.sub(r"\s+", " ", parser.title)).strip()
    return title, parser.blocks


def fact_density(text: str) -> float:
    c = signal_counts(text)
    signals = c["dates"] * 2 + c["money"] * 2 + c["numbers"] + c["conditions"] + c["exceptions"] * 2 + c["must"] + c["may"] + c["negations"]
    return signals / max(1, len(words(text)) / 25)


def _is_boilerplate(text: str) -> bool:
    low = text.lower()
    return any(
        k in low
        for k in (
            "official website of the united states",
            "secure .gov websites",
            "a .gov website belongs",
            "share sensitive information only",
            "javascript",
            "cookie",
            "last updated",
            "was this page helpful",
            "sign up for",
            "subscribe",
        )
    ) or len(words(text)) < 6


def _coherent(paras: list[str]) -> bool:
    """Reject windows that read as navigation, worksheets or dangling fragments."""
    first, last = paras[0], paras[-1].rstrip()
    if first[:1] in "($•" or first[:1].isdigit() or first[:1].islower():
        return False
    if last.endswith((":", "?")) or not last.endswith((".", ")", "”", '"')):
        return False
    if " ." in " ".join(paras) or "call ." in " ".join(paras):  # text lost from a link or widget
        return False
    short = sum(len(words(p)) < 8 for p in paras)
    return short <= len(paras) / 3


def propose_excerpts(blocks: list[tuple[str, str]], max_per_page: int) -> list[str]:
    """Greedy windows of consecutive body blocks within MIN..MAX chars, ranked by fact density.

    Headings are kept as their own paragraph so the Writer sees document structure; list items
    under the same heading are joined into one paragraph.
    """
    paras: list[str] = []
    is_list: list[bool] = []
    new_list = True
    for tag, text in blocks:
        if tag == "list_break":
            new_list = True
            continue
        if _is_boilerplate(text):
            continue
        if tag == "li" and not new_list and is_list and is_list[-1]:
            paras[-1] += "\n• " + text
        elif tag == "li":
            # A list is only kept when introduced by a sentence; orphaned items lose their lead-in.
            if not paras or is_list[-1]:
                continue
            paras.append("• " + text)
            is_list.append(True)
            new_list = False
        else:
            paras.append(text)
            is_list.append(False)
    windows: list[tuple[float, int, int, str]] = []
    for i in range(len(paras)):
        acc: list[str] = []
        for j in range(i, len(paras)):
            acc.append(paras[j])
            joined = "\n\n".join(acc)
            if len(joined) > MAX_CHARS:
                break
            if len(joined) >= MIN_CHARS and not is_list[i] and _coherent(acc):
                windows.append((fact_density(joined), i, j, joined))
    windows.sort(key=lambda w: -w[0])
    chosen: list[tuple[int, int, str]] = []
    for score, i, j, text in windows:
        if score < 1.0 or len(chosen) >= max_per_page:
            continue
        if any(not (j < a or i > b) for a, b, _ in chosen):
            continue
        chosen.append((i, j, text))
    return [t for _, _, t in sorted(chosen)]


def build(sources_path: Path, out_path: Path, max_per_page: int = 3, log=print) -> list[Excerpt]:
    spec = json.loads(sources_path.read_text())
    drop = set(spec.get("drop", []))
    today = date.today().isoformat()
    out: list[Excerpt] = []
    for src in spec["sources"]:
        doc_id = src["doc_id"]
        if "text" in src:  # a hand-curated excerpt, e.g. the app's FAFSA sample
            out.append(Excerpt(f"{doc_id}-01", doc_id, src["domain"], src["agency"], src["title"], src["url"], src["retrieved"], src["text"]))
            log(f" 1 excerpts  {src['domain']:16s} {src['url']} (curated)")
            continue
        try:
            page = fetch(src["url"])
        except Exception as exc:  # network errors are reported, not fatal
            log(f"skip {src['url']}: {exc}")
            continue
        title, blocks = blocks_from_html(page)
        texts = propose_excerpts(blocks, src.get("max_excerpts", spec.get("max_excerpts_per_page", max_per_page)))
        kept = 0
        for k, text in enumerate(texts):
            excerpt_id = f"{doc_id}-{k + 1:02d}"
            if excerpt_id in drop:
                continue
            out.append(Excerpt(excerpt_id, doc_id, src["domain"], src["agency"], src.get("title") or title, src["url"], today, text))
            kept += 1
        log(f"{kept:2d} excerpts  {src['domain']:16s} {src['url']}")
    out = _dedupe(out, log)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for e in out:
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
    return out


def _dedupe(excerpts: list[Excerpt], log) -> list[Excerpt]:
    """Agencies reuse boilerplate across pages; keep the first copy of near-identical excerpts."""
    kept: list[Excerpt] = []
    for e in excerpts:
        twin = next((k for k in kept if jaccard(k.text, e.text) > 0.7), None)
        if twin:
            log(f"drop {e.excerpt_id}: near-duplicate of {twin.excerpt_id}")
            continue
        kept.append(e)
    return kept


def load(path: Path) -> list[Excerpt]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    excerpts = [Excerpt(**r) for r in rows]
    ids = [e.excerpt_id for e in excerpts]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate excerpt_id in corpus")
    for e in excerpts:
        if e.domain not in DOMAINS:
            raise ValueError(f"{e.excerpt_id}: unknown domain {e.domain}")
        if not 80 <= len(e.text) <= 24000:
            raise ValueError(f"{e.excerpt_id}: app accepts 80–24,000 characters")
    return excerpts
