"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

from bs4 import BeautifulSoup, NavigableString, Tag
from rank_bm25 import BM25Okapi

_LEGAL_SUFFIX_TAIL_RE = re.compile(
    r"(?:,?\s+(?:inc|corp|corporation|ltd|limited|plc|llc|co)\.?)+$",
    re.IGNORECASE,
)
_TRAILING_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_FY_YEAR_RE = re.compile(r"\bFY\s*(20\d{2})\b", re.IGNORECASE)

_DOC_TYPE_LABELS = {
    "annual_report": "Annual Report",
    "earnings_call": "Earnings Call",
    "research_report": "Research Report",
}


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _parse_table_rows(table_tag: Tag) -> tuple[str, list[str], list[tuple[bool, list[str]]]]:
    """Extract caption, column headers, and body rows as (is_section_row, cell_texts)."""
    caption_tag = table_tag.find("caption")
    caption = _clean_ws(caption_tag.get_text(" ", strip=True)) if caption_tag else ""

    headers: list[str] = []
    thead = table_tag.find("thead")
    header_trs: list[Tag] = []
    if thead:
        header_trs = thead.find_all("tr")
    else:
        first_tr = table_tag.find("tr")
        if first_tr and first_tr.find("th"):
            header_trs = [first_tr]

    if header_trs:
        # Handle single or multi-row headers (combining stacked labels if present).
        grid: list[list[str]] = []
        for tr in header_trs:
            row_cells: list[str] = []
            for cell in tr.find_all(["th", "td"], recursive=False):
                text = _clean_ws(cell.get_text(" ", strip=True))
                try:
                    span = max(1, int(cell.get("colspan", 1)))
                except (TypeError, ValueError):
                    span = 1
                row_cells.extend([text] * span)
            if row_cells:
                grid.append(row_cells)
        if grid:
            ncols = max(len(r) for r in grid)
            for col_idx in range(ncols):
                parts = []
                for r in grid:
                    val = r[col_idx] if col_idx < len(r) else ""
                    if val and (not parts or parts[-1] != val):
                        parts.append(val)
                headers.append(" ".join(parts))

    tbody = table_tag.find("tbody")
    if tbody:
        body_trs = tbody.find_all("tr")
        tfoot = table_tag.find("tfoot")
        if tfoot:
            body_trs.extend(tfoot.find_all("tr"))
    else:
        header_set = set(header_trs)
        body_trs = [tr for tr in table_tag.find_all("tr") if tr not in header_set]

    rows: list[tuple[bool, list[str]]] = []
    for tr in body_trs:
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        texts = [_clean_ws(c.get_text(" ", strip=True)) for c in cells]
        if not any(texts):
            continue
        # Detect section/group heading row (single cell, or colspan spanning multiple columns).
        try:
            first_colspan = int(cells[0].get("colspan", 1))
        except (TypeError, ValueError):
            first_colspan = 1
        is_section = (
            len(cells) == 1
            or (first_colspan > 1 and len(cells) == 1)
            or ("section" in (tr.get("class") or []) and len(cells) == 1)
        )
        rows.append((is_section, texts))

    return caption, headers, rows


def _format_table_data_row(row_label: str, pairs: list[str], max_line_chars: int | None = None) -> list[str]:
    """Format one data row into one or more lines, each <= max_line_chars, preserving row_label."""
    if max_line_chars is None:
        max_line_chars = MAX_LINE_CHARS
    if not pairs:
        return [row_label[:max_line_chars]] if row_label else []
    full = f"{row_label} | " + " | ".join(pairs)
    if len(full) <= max_line_chars:
        return [full]

    lines: list[str] = []
    current = f"{row_label} | {pairs[0]}"
    for pair in pairs[1:]:
        candidate = f"{current} | {pair}"
        if len(candidate) <= max_line_chars:
            current = candidate
        else:
            lines.append(current)
            current = f"{row_label} | {pair}"
    lines.append(current)
    return lines


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(table_html, "lxml")
    table_tag = soup.find("table")
    if table_tag is None:
        return ""

    caption, headers, rows = _parse_table_rows(table_tag)
    lines: list[str] = []
    if caption:
        lines.append(caption)

    for is_section, texts in rows:
        if is_section:
            lines.append(texts[0])
            continue
        row_label = texts[0]
        pairs: list[str] = []
        for idx in range(1, len(texts)):
            val = texts[idx]
            col_header = headers[idx] if idx < len(headers) else ""
            if col_header:
                pairs.append(f"{col_header}: {val}")
            else:
                pairs.append(val)
        lines.extend(_format_table_data_row(row_label, pairs))

    return "\n".join(lines)


def _extract_document_metadata(file_name: str, soup: BeautifulSoup) -> dict[str, Any]:
    """Extract canonical document metadata (source, company, fiscal_year, doc_type) from HTML."""
    h1_tag = soup.find("h1")
    h1_text = _clean_ws(h1_tag.get_text(" ", strip=True)) if h1_tag else ""
    h2_tags = soup.find_all("h2")
    first_h2 = _clean_ws(h2_tags[0].get_text(" ", strip=True)) if h2_tags else ""
    subtitle_tag = soup.find("p", class_="subtitle")
    subtitle_text = _clean_ws(subtitle_tag.get_text(" ", strip=True)) if subtitle_tag else ""
    title_tag = soup.find("title")
    title_text = _clean_ws(title_tag.get_text(" ", strip=True)) if title_tag else ""
    broker_tag = soup.find(class_="broker")
    broker_text = _clean_ws(broker_tag.get_text(" ", strip=True)) if broker_tag else ""
    cover_tag = soup.find("div", class_="cover")
    cover_text = _clean_ws(cover_tag.get_text(" ", strip=True)) if cover_tag else ""

    # 1. Determine doc_type
    header_blob = f"{broker_text} | {first_h2} | {subtitle_text} | {title_text}".lower()
    if broker_tag is not None or "results review" in header_blob or "equity research" in header_blob:
        doc_type = "research_report"
    elif "earnings conference call" in header_blob or "earnings call" in header_blob:
        doc_type = "earnings_call"
    else:
        doc_type = "annual_report"

    # 2. Extract company name from <h1> (removing trailing exchange/ticker and legal suffix)
    company_raw = _TRAILING_PAREN_RE.sub("", h1_text).strip()
    if not company_raw and title_text:
        # Fallback to <title>
        parts = [p.strip() for p in title_text.split("|")]
        candidate = parts[1] if doc_type == "research_report" and len(parts) >= 2 else parts[0]
        candidate = re.sub(r"\s+Q4\b.*$", "", candidate, flags=re.IGNORECASE)
        company_raw = _TRAILING_PAREN_RE.sub("", candidate).strip()
    company_clean = _LEGAL_SUFFIX_TAIL_RE.sub("", company_raw).strip() or company_raw

    # 3. Extract fiscal_year (prioritizing report/call/review title over publication date)
    fiscal_year: int | None = None
    if doc_type == "annual_report":
        for text in (subtitle_text, cover_text, title_text):
            m = _YEAR_RE.search(text)
            if m:
                fiscal_year = int(m.group(1))
                break
    elif doc_type == "earnings_call":
        for text in (first_h2, title_text):
            m = _YEAR_RE.search(text)
            if m:
                fiscal_year = int(m.group(1))
                break
    else:  # research_report
        for text in (first_h2, title_text):
            m = _FY_YEAR_RE.search(text) or _YEAR_RE.search(text)
            if m:
                fiscal_year = int(m.group(1))
                break

    if fiscal_year is None:
        m = _YEAR_RE.search(soup.get_text(" ", strip=True)[:500])
        fiscal_year = int(m.group(1)) if m else 2025

    meta: dict[str, Any] = {
        "source": file_name,
        "company": company_clean,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type,
    }
    if broker_text:
        broker_name = broker_text.split("|")[0].split("—")[0].strip()
        if broker_name:
            meta["broker"] = broker_name
    return meta


def _split_long_block(text: str, max_chars: int) -> list[str]:
    """Split a single overly long text block at sentence or word boundaries."""
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    parts: list[str] = []
    buf = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if buf:
                parts.append(buf)
                buf = ""
            # Hard split on word boundaries
            words = sent.split(" ")
            cur = ""
            for w in words:
                cand = f"{cur} {w}".strip() if cur else w
                if len(cand) <= max_chars:
                    cur = cand
                else:
                    if cur:
                        parts.append(cur)
                    cur = w[:max_chars]
            if cur:
                parts.append(cur)
        else:
            cand = f"{buf} {sent}".strip() if buf else sent
            if len(cand) <= max_chars:
                buf = cand
            else:
                if buf:
                    parts.append(buf)
                buf = sent
    if buf:
        parts.append(buf)
    return parts


def _chunk_text_blocks(
    blocks: list[str],
    header: str,
    base_meta: dict[str, Any],
    section: str,
    target_chars: int = 1250,
    max_chars: int | None = None,
) -> list[Document]:
    """Pack narrative blocks into chunks <= max_chars with a contextual header and light overlap."""
    if max_chars is None:
        max_chars = MAX_CHUNK_CHARS
    clean_blocks = [b.strip() for b in blocks if b and b.strip()]
    if not clean_blocks:
        return []

    prefix = f"{header}\n" if header else ""
    budget = min(target_chars, max_chars) - len(prefix)
    hard_budget = max_chars - len(prefix)
    if budget < 200:
        budget = hard_budget

    # Expand any single block that exceeds hard_budget.
    units: list[str] = []
    for blk in clean_blocks:
        if len(blk) <= hard_budget:
            units.append(blk)
        else:
            units.extend(_split_long_block(blk, hard_budget))

    chunks: list[Document] = []
    cur_units: list[str] = []
    cur_len = 0

    for unit in units:
        add_len = len(unit) + (1 if cur_units else 0)
        if cur_units and cur_len + add_len > budget:
            content = prefix + "\n".join(cur_units)
            chunks.append(Document(page_content=content, metadata={**base_meta, "section": section, "is_table": False}))
            # Carry the last short block as overlap if it fits comfortably with the next unit.
            prev_tail = cur_units[-1]
            if len(prev_tail) <= 220 and len(prev_tail) + 1 + len(unit) <= hard_budget:
                cur_units = [prev_tail, unit]
                cur_len = len(prev_tail) + 1 + len(unit)
            else:
                cur_units = [unit]
                cur_len = len(unit)
        else:
            cur_units.append(unit)
            cur_len += add_len

    if cur_units:
        content = prefix + "\n".join(cur_units)
        chunks.append(Document(page_content=content, metadata={**base_meta, "section": section, "is_table": False}))

    return chunks


def _chunk_table_tag(
    table_tag: Tag,
    header: str,
    base_meta: dict[str, Any],
    section: str,
    max_chars: int | None = None,
) -> list[Document]:
    """Convert one <table> via table_to_text and split across chunks at row boundaries if > max_chars."""
    if max_chars is None:
        max_chars = MAX_CHUNK_CHARS
    table_text = table_to_text(str(table_tag))
    if not table_text:
        return []

    table_class = " ".join(table_tag.get("class") or [])
    caption_tag = table_tag.find("caption")
    caption = _clean_ws(caption_tag.get_text(" ", strip=True)) if caption_tag else ""
    chunk_meta = {
        **base_meta,
        "section": section,
        "is_table": True,
        "table_class": table_class,
        "table_caption": caption,
    }

    prefix = f"{header}\n" if header else ""
    full = prefix + table_text
    if len(full) <= max_chars:
        return [Document(page_content=full, metadata=chunk_meta)]

    # Split a large table (e.g., balance sheet) on row boundaries, repeating header + caption.
    lines = table_text.splitlines()
    has_caption_line = bool(caption and lines and lines[0] == caption)
    body_lines = lines[1:] if has_caption_line else lines
    cont_prefix = prefix + (f"{caption}\n" if has_caption_line else "")

    chunks: list[Document] = []
    cur_lines: list[str] = []
    cur_len = len(cont_prefix)
    active_subheaders: list[str] = []

    for line in body_lines:
        is_sub = "|" not in line
        line_cost = len(line) + (1 if cur_lines else 0)
        if cur_lines and cur_len + line_cost > max_chars:
            chunks.append(Document(page_content=cont_prefix + "\n".join(cur_lines), metadata=chunk_meta))
            # Repeat active table subsection header on continuation chunk for clarity.
            seed: list[str] = []
            if not is_sub and active_subheaders:
                seed = active_subheaders[-1:]
            cur_lines = seed + [line]
            cur_len = len(cont_prefix) + sum(len(x) for x in cur_lines) + max(0, len(cur_lines) - 1)
        else:
            cur_lines.append(line)
            cur_len += line_cost
        if is_sub:
            active_subheaders.append(line)

    if cur_lines:
        chunks.append(Document(page_content=cont_prefix + "\n".join(cur_lines), metadata=chunk_meta))

    return chunks


def _element_to_text(tag: Tag) -> str:
    """Render a non-table block element (p, div, ul, ol) into clean plain text."""
    if tag.name in ("ul", "ol"):
        items = [_clean_ws(li.get_text(" ", strip=True)) for li in tag.find_all("li", recursive=False)]
        items = [it for it in items if it]
        return "\n".join(f"- {it}" for it in items)
    # Preserve <br> line breaks inside paragraphs (e.g. CEO signature block).
    parts: list[str] = []
    for child in tag.descendants:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        elif isinstance(child, Tag) and child.name == "br":
            parts.append("\n")
    raw = "".join(parts)
    lines = [_clean_ws(ln) for ln in raw.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _chunk_document_impl(file_name: str, html: str, *, include_header: bool = True) -> list[Document]:
    """Internal chunker supporting an optional contextual header toggle for ablation studies."""
    soup = BeautifulSoup(html, "lxml")
    base_meta = _extract_document_metadata(file_name, soup)

    # Remove navigation, styles, and scripts before chunking body content.
    for tag in soup.find_all(["nav", "style", "script"]):
        tag.decompose()

    body = soup.body or soup
    doc_label = _DOC_TYPE_LABELS.get(base_meta["doc_type"], base_meta["doc_type"])
    broker_suffix = f" ({base_meta['broker']})" if base_meta.get("broker") else ""
    doc_prefix = f"{base_meta['company']} | {doc_label} {base_meta['fiscal_year']}{broker_suffix}"

    def make_header(h2: str, h3: str) -> tuple[str, str]:
        sec_parts = [p for p in (h2, h3) if p]
        section = " > ".join(sec_parts) if sec_parts else "Header"
        header = f"{doc_prefix} | {section}" if include_header else ""
        return header, section

    chunks: list[Document] = []
    cur_h2 = ""
    cur_h3 = ""
    pending_blocks: list[str] = []
    pending_speaker: str | None = None
    skip_toc = False

    def flush_pending() -> None:
        nonlocal pending_blocks, pending_speaker
        if pending_speaker:
            pending_blocks.append(pending_speaker)
            pending_speaker = None
        if pending_blocks:
            header, section = make_header(cur_h2, cur_h3)
            chunks.extend(_chunk_text_blocks(pending_blocks, header, base_meta, section))
            pending_blocks = []

    for child in body.children:
        if isinstance(child, NavigableString):
            text = _clean_ws(str(child))
            if text:
                pending_blocks.append(text)
            continue
        if not isinstance(child, Tag):
            continue

        name = child.name.lower()
        if name == "h1":
            text = _clean_ws(child.get_text(" ", strip=True))
            if text:
                pending_blocks.append(text)
        elif name == "h2":
            flush_pending()
            heading = _clean_ws(child.get_text(" ", strip=True))
            if heading.lower() == "contents":
                skip_toc = True
                continue
            skip_toc = False
            cur_h2 = heading
            cur_h3 = ""
        elif name == "h3":
            flush_pending()
            skip_toc = False
            cur_h3 = _clean_ws(child.get_text(" ", strip=True))
        elif skip_toc and name in ("ol", "ul"):
            # Skip table-of-contents list to avoid noisy chunks without facts.
            skip_toc = False
            continue
        elif name == "table":
            flush_pending()
            header, section = make_header(cur_h2, cur_h3)
            chunks.extend(_chunk_table_tag(child, header, base_meta, section))
        elif name == "div" and "cover" in (child.get("class") or []):
            # Flatten cover block cleanly into the initial overview chunk.
            lines = [_clean_ws(el.get_text(" ", strip=True)) for el in child.find_all(["h1", "h2", "p", "div"], recursive=False)]
            lines = [ln for ln in lines if ln]
            if lines:
                pending_blocks.append("\n".join(lines))
        elif name == "p" and "speaker" in (child.get("class") or []):
            # Keep speaker label attached to their following remark.
            if pending_speaker:
                pending_blocks.append(pending_speaker)
            pending_speaker = _clean_ws(child.get_text(" ", strip=True))
        else:
            # Handle containers that might embed nested tables.
            nested_tables = child.find_all("table")
            if nested_tables:
                flush_pending()
                header, section = make_header(cur_h2, cur_h3)
                for tbl in nested_tables:
                    chunks.extend(_chunk_table_tag(tbl, header, base_meta, section))
            else:
                text = _element_to_text(child)
                if text:
                    if pending_speaker:
                        pending_blocks.append(f"{pending_speaker}: {text}")
                        pending_speaker = None
                    else:
                        pending_blocks.append(text)

    flush_pending()
    return chunks


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    return _chunk_document_impl(file_name, html, include_header=True)


_PARSE_LOCK = threading.Lock()
_PARSE_CACHE: dict[str, dict[str, Any]] = {}
_PARSE_LLM: ChatDeepSeek | None = None
_VERIFY_LLM: ChatDeepSeek | None = None

_VERIFY_PROMPT = """Decide whether the retrieved passages contain the specific information needed to answer the question.

Context:
{context}

Question: {question}

Rules:
- Reply YES if the context explicitly provides the specific metric, fact, entity, or numbers needed to answer the question for the requested company (or both companies, for a comparison) and fiscal year.
- Note: An annual report for year Y also reports exact comparative figures for year Y-1; an earnings call or research report for year Y may report guidance or forecasts for year Y+1 or Y+2.
- Reply NO if the specific metric, breakdown, rate, or fact requested by the question is NOT disclosed in the context (even if other financial figures or related topics appear), or if the context is about a different company or a year not present in the passages.
- Do not infer or fabricate undisclosed figures.
- Reply with ONLY one word: YES or NO.

Answer:"""

_PARSE_PROMPT = """Extract structured query metadata from a financial question about companies.

Return ONLY valid JSON with these exact keys:
- "companies": list of strings — every subject company the question asks about, exactly as named in the question (without possessive "'s"). Include companies even if they sound unfamiliar. Do NOT include brokers/research firms (e.g., equity research firms, banks, securities firms that issue ratings/target prices/forecasts) or audit firms.
- "fiscal_year": integer (e.g. 2024, 2025, 2026) or null — the fiscal year the question asks about ("FY2024" and "31 December 2024" both give 2024; if a question asks about guidance/forecast for FY2026 on a FY2025 call or review, give 2026; if no year is named, give null).
- "doc_type": one of "earnings_call", "research_report", "annual_report":
  * "earnings_call" if the question asks about an earnings call or conference call.
  * "research_report" if the question asks about a broker's rating, target price, forecast/estimate, or results review.
  * "annual_report" otherwise.

Question: {question}
JSON:"""

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
    "from", "had", "has", "have", "how", "in", "is", "it", "its", "many", "more",
    "much", "of", "on", "or", "s", "set", "that", "the", "their", "to", "was",
    "were", "what", "which", "who", "with", "company", "companies", "usd",
    "million", "millions", "percent", "percentage", "higher", "lower", "larger",
    "value", "end", "fy", "year", "years", "december", "31", "give", "report",
    "reported", "hold", "held", "generate", "generated", "earn", "earned", "spend",
    "spent", "announce", "announced", "shares", "share", "single", "large",
}

_STEM_MAP = {
    "inventories": "inventory",
    "headquartered": "headquarter",
    "headquarters": "headquarter",
    "borrowings": "borrowing",
    "employees": "employee",
    "employed": "employee",
    "receivables": "receivable",
    "audited": "audit",
    "auditor": "audit",
    "auditors": "audit",
    "revenues": "revenue",
    "assets": "asset",
    "liabilities": "liability",
    "expenses": "expense",
    "activities": "activity",
    "segments": "segment",
    "regions": "region",
    "repurchases": "repurchase",
    "forecasts": "forecast",
    "forecasted": "forecast",
    "estimates": "estimate",
    "estimated": "estimate",
    "guided": "guidance",
    "guide": "guidance",
    "equivalents": "equivalent",
    "officers": "officer",
    "directors": "director",
    "ratings": "rating",
    "prices": "price",
    "customers": "customer",
    "purchases": "purchase",
    "statements": "statement",
    "profits": "profit",
    "incomes": "income",
}

_SYNONYM_EXPANSIONS: dict[str, list[str]] = {
    "headquarter": ["headquarter", "city"],
    "employee": ["employee", "people", "function"],
    "headcount": ["employee", "people", "function"],
    "audit": ["audit", "independent", "unqualified"],
    "cfo": ["chief", "financial", "officer", "executive"],
    "ceo": ["chief", "executive", "officer"],
    "inventory": ["inventory", "balance", "sheet", "current", "asset"],
    "receivable": ["receivable", "account", "trade", "net"],
    "borrowing": ["borrowing", "long", "term", "debt", "liability"],
    "debt": ["borrowing", "long", "term", "debt"],
    "cash": ["cash", "equivalent"],
    "guidance": ["guidance", "outlook", "expect", "growth"],
    "repurchase": ["repurchase", "buyback", "programme", "program"],
    "buyback": ["repurchase", "buyback", "programme", "program"],
    "forecast": ["forecast", "estimate", "summary"],
    "rating": ["rating", "buy", "hold", "reduce"],
    "target": ["target", "price", "valuation"],
}


def _strip_possessive(name: str) -> str:
    name = _clean_ws(name)
    name = re.sub(r"(?:'s|’s|s'|s’)$", lambda m: "s" if m.group(0).startswith("s") else "", name).strip()
    return name


def _clean_parsed_query(raw: dict[str, Any], question: str) -> dict[str, Any]:
    """Apply deterministic validation guardrails to a parsed query dictionary."""
    q_lower = question.lower()

    # 1. Companies list
    raw_cos = raw.get("companies")
    if isinstance(raw_cos, str):
        raw_cos = [raw_cos]
    companies: list[str] = []
    seen_keys: set[str] = set()
    if isinstance(raw_cos, (list, tuple)):
        for item in raw_cos:
            if not isinstance(item, str):
                continue
            cleaned = _strip_possessive(item)
            ck = company_key(cleaned)
            if cleaned and ck and ck not in seen_keys:
                seen_keys.add(ck)
                companies.append(cleaned)

    # 2. Fiscal year cross-checked against literal 4-digit years in the question (supports FY2025 / FY2026E / 2024)
    years_in_q = [int(y) for y in re.findall(r"(?:\bFY\s*|\b)(20\d{2})(?:[AE])?\b", question, flags=re.IGNORECASE)]
    unique_years = list(dict.fromkeys(years_in_q))
    llm_year = as_year(raw.get("fiscal_year"))
    if not unique_years:
        fiscal_year = None
    elif len(unique_years) == 1:
        fiscal_year = unique_years[0]
    else:
        # Multiple years mentioned (e.g., Q4 FY2025 call ... guide for FY2026): prefer LLM choice if valid.
        fiscal_year = llm_year if llm_year in unique_years else unique_years[-1]

    # 3. Document type cross-checked with strong lexical cues
    doc_type = raw.get("doc_type")
    if "earnings call" in q_lower or "conference call" in q_lower:
        doc_type = "earnings_call"
    elif any(cue in q_lower for cue in ("results review", "target price", "investment rating", "equity research", "forecast")):
        doc_type = "research_report"
    elif doc_type not in DOC_TYPES:
        doc_type = "annual_report"

    return {
        "companies": companies,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type,
    }


def _fallback_parse_query(question: str) -> dict[str, Any]:
    """Regex fallback if the LLM parser ever errors out."""
    # Extract capitalized multi-word phrases as rough company candidates
    cands = re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", question)
    skip = {"Chief Financial Officer", "Chief Executive Officer", "Asia Pacific", "Middle East"}
    companies = [c for c in cands if c not in skip]
    return _clean_parsed_query({"companies": companies, "fiscal_year": None, "doc_type": "annual_report"}, question)


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    global _PARSE_LLM
    with _PARSE_LOCK:
        cached = _PARSE_CACHE.get(question)
        if cached is not None:
            return dict(cached)
        if _PARSE_LLM is None:
            _PARSE_LLM = make_llm(temperature=0.0, thinking=False, max_tokens=160)
        llm = _PARSE_LLM

    try:
        resp = str(llm.invoke(_PARSE_PROMPT.format(question=question)).content).strip()
        # Extract JSON object from response (handles optional markdown fences)
        m = re.search(r"\{.*\}", resp, re.S)
        raw = json.loads(m.group(0)) if m else {}
        parsed = _clean_parsed_query(raw if isinstance(raw, dict) else {}, question)
    except Exception:
        parsed = _fallback_parse_query(question)

    with _PARSE_LOCK:
        _PARSE_CACHE[question] = dict(parsed)
    return parsed


def _ws_tokens(text: str) -> list[str]:
    return text.lower().split()


def _lex_tokens(text: str, *, expand_synonyms: bool = False) -> list[str]:
    """Clean financial-domain tokenizer with light normalization and optional synonym expansion."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(?:'s|’s)\b", "", text)
    raw_tokens = re.findall(r"[a-z0-9]+", text)
    tokens: list[str] = []
    for tok in raw_tokens:
        # Split fy2025 -> fy2025 + 2025
        m_fy = re.fullmatch(r"fy(20\d{2}[ae]?)", tok)
        if m_fy:
            tokens.append(tok)
            yr_digits = m_fy.group(1)[:4]
            tokens.append(yr_digits)
            continue
        if tok in _STOPWORDS:
            continue
        norm = _STEM_MAP.get(tok, tok)
        tokens.append(norm)
        if expand_synonyms and norm in _SYNONYM_EXPANSIONS:
            for syn in _SYNONYM_EXPANSIONS[norm]:
                if syn != norm:
                    tokens.append(syn)
    return tokens


def _norm_phrase_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(?:'s|’s)\b", "", text)
    return " " + " ".join(re.findall(r"[a-z0-9]+", text)) + " "


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    ws_corpus = [_ws_tokens(c.page_content) for c in chunks]
    lex_corpus = [_lex_tokens(c.page_content, expand_synonyms=False) for c in chunks]
    norm_texts = [_norm_phrase_text(c.page_content) for c in chunks]
    norm_captions = [_norm_phrase_text(c.metadata.get("table_caption", "")) for c in chunks]
    norm_sections = [_norm_phrase_text(c.metadata.get("section", "")) for c in chunks]

    by_company: dict[str, list[int]] = {}
    by_company_type: dict[tuple[str, str], list[int]] = {}
    by_company_type_year: dict[tuple[str, str, int], list[int]] = {}
    company_doc_years: dict[tuple[str, str], set[int]] = {}

    for idx, chunk in enumerate(chunks):
        meta = chunk.metadata or {}
        ckey = company_key(meta.get("company", ""))
        dtype = meta.get("doc_type", "")
        fyear = as_year(meta.get("fiscal_year"))
        by_company.setdefault(ckey, []).append(idx)
        by_company_type.setdefault((ckey, dtype), []).append(idx)
        if fyear is not None:
            by_company_type_year.setdefault((ckey, dtype, fyear), []).append(idx)
            company_doc_years.setdefault((ckey, dtype), set()).add(fyear)

    return {
        "chunks": chunks,
        "bm25_ws": BM25Okapi(ws_corpus) if chunks else None,
        "bm25_lex": BM25Okapi(lex_corpus) if chunks else None,
        "norm_texts": norm_texts,
        "norm_captions": norm_captions,
        "norm_sections": norm_sections,
        "by_company": by_company,
        "by_company_type": by_company_type,
        "by_company_type_year": by_company_type_year,
        "company_doc_years": {k: sorted(v) for k, v in company_doc_years.items()},
        "known_companies": set(by_company.keys()),
    }


def _select_company_pool(
    index: dict[str, Any],
    ckey: str,
    doc_type: str,
    fiscal_year: int | None,
) -> tuple[list[int], str | None]:
    """Return (candidate_chunk_indices, failure_reason_or_None) for one company."""
    if ckey not in index["known_companies"]:
        return [], "unknown_company"

    avail_years = index["company_doc_years"].get((ckey, doc_type), [])
    if not avail_years:
        return [], "missing_doc_type"

    if doc_type == "annual_report":
        if fiscal_year is None:
            return list(index["by_company_type"].get((ckey, doc_type), [])), None
        if fiscal_year in avail_years:
            return list(index["by_company_type_year"].get((ckey, doc_type, fiscal_year), [])), None
        if (fiscal_year + 1) in avail_years:
            # Prior-year comparative figures appear in the following year's annual report (e.g., 2023 in 2024 AR).
            return list(index["by_company_type_year"].get((ckey, doc_type, fiscal_year + 1), [])), None
        return [], "year_not_covered"

    if doc_type == "earnings_call":
        if fiscal_year is None:
            return list(index["by_company_type"].get((ckey, doc_type), [])), None
        if fiscal_year in avail_years:
            return list(index["by_company_type_year"].get((ckey, doc_type, fiscal_year), [])), None
        if (fiscal_year - 1) in avail_years:
            # Q4/FY(Y) earnings call provides guidance for FY(Y+1).
            return list(index["by_company_type_year"].get((ckey, doc_type, fiscal_year - 1), [])), None
        return [], "year_not_covered"

    # research_report covers Y-1 (actual), Y (actual), Y+1 (estimate), Y+2 (estimate)
    if fiscal_year is None:
        return list(index["by_company_type"].get((ckey, doc_type), [])), None
    matched_years = [y for y in avail_years if (y - 1) <= fiscal_year <= (y + 2)]
    if matched_years:
        pool: list[int] = []
        for y in matched_years:
            pool.extend(index["by_company_type_year"].get((ckey, doc_type, y), []))
        return pool, None
    return [], "year_not_covered"


def _strip_companies_from_question(question: str, companies: list[str]) -> str:
    """Remove company names from the query string so within-company scoring focuses on the metric/topic."""
    out = question
    for co in sorted(companies, key=len, reverse=True):
        if co:
            out = re.sub(re.escape(co), " ", out, flags=re.IGNORECASE)
    return out


def _score_candidates(
    index: dict[str, Any],
    cand_idxs: list[int],
    question: str,
    parsed: dict[str, Any],
    *,
    enhanced_lexical: bool,
    within_single_company: bool,
) -> list[tuple[float, int]]:
    """Score candidate chunk indices and return sorted (score, idx) pairs descending."""
    if not cand_idxs:
        return []

    if not enhanced_lexical:
        scores = index["bm25_ws"].get_scores(_ws_tokens(question))
        return sorted(((float(scores[i]), i) for i in cand_idxs), key=lambda x: x[0], reverse=True)

    # Focus lexical query on the topic/metric when already filtered to one company.
    topic_q = _strip_companies_from_question(question, parsed.get("companies", [])) if within_single_company else question
    q_tokens = _lex_tokens(topic_q, expand_synonyms=True)
    if not q_tokens:
        q_tokens = _lex_tokens(question, expand_synonyms=True)
    base_scores = index["bm25_lex"].get_scores(q_tokens)

    # Build content bigrams/trigrams from the topic query for exact phrase matching.
    core_tokens = [t for t in _lex_tokens(topic_q, expand_synonyms=False) if not re.fullmatch(r"20\d{2}", t)]
    bigrams = [f" {core_tokens[i]} {core_tokens[i+1]} " for i in range(len(core_tokens) - 1)]
    trigrams = [f" {core_tokens[i]} {core_tokens[i+1]} {core_tokens[i+2]} " for i in range(len(core_tokens) - 2)]

    q_lower = question.lower()
    doc_type = parsed.get("doc_type", "annual_report")
    fiscal_year = parsed.get("fiscal_year")
    is_exec_q = any(k in q_lower for k in ("chief financial officer", "chief executive officer", "cfo", "ceo", "director", "board"))
    is_audit_q = "audit" in q_lower
    is_hq_q = "headquarter" in q_lower
    is_quant_q = not (is_exec_q or is_audit_q or is_hq_q) and (
        any(k in q_lower for k in (
            "how much", "how many", "usd", "percent", "revenue", "income", "profit",
            "assets", "equity", "cash", "borrowing", "receivable", "inventories",
            "employees", "which company had more", "which company held more",
            "which company had the higher", "target price", "forecast", "repurchase",
        ))
    )

    chunks = index["chunks"]
    norm_texts = index["norm_texts"]
    norm_captions = index["norm_captions"]
    norm_sections = index["norm_sections"]

    scored: list[tuple[float, int]] = []
    for idx in cand_idxs:
        chunk = chunks[idx]
        meta = chunk.metadata or {}
        score = float(base_scores[idx])
        ntext = norm_texts[idx]
        ncap = norm_captions[idx]
        nsec = norm_sections[idx]
        is_table = bool(meta.get("is_table"))
        tclass = meta.get("table_class", "")

        # Phrase match bonuses (bigrams & trigrams)
        for bg in bigrams:
            if bg in ntext:
                score += 2.2
            if bg in ncap or bg in nsec:
                score += 1.5
        for tg in trigrams:
            if tg in ntext:
                score += 3.0

        # Year presence bonus (especially helpful for split balance sheets / multi-year docs)
        if fiscal_year is not None and f" {fiscal_year} " in ntext:
            score += 0.8

        # Section & table priors tailored to financial document layout
        if doc_type == "annual_report":
            if is_quant_q:
                if is_table:
                    score = score * 1.25 + 2.0
                if "letter to shareholders" in nsec:
                    score *= 0.60
                elif "risk factors" in nsec:
                    score *= 0.50
                if "employee" in q_lower and tclass == "employees":
                    score += 4.0
                if "receivable" in q_lower and tclass in ("receivables", "balance_sheet"):
                    score += 2.5
                if "borrowing" in q_lower and tclass in ("borrowings", "balance_sheet"):
                    score += 2.5
                if "segment" in q_lower and tclass == "segments":
                    score += 4.0
                if any(r in q_lower for r in ("asia pacific", "america", "europe", "middle east", "africa", "emea", "apac", "region")) and tclass == "regions":
                    score += 4.0
            elif is_exec_q:
                if "executive officers" in nsec or tclass == "executives":
                    score += 6.0
                elif "corporate governance" in nsec:
                    score += 3.0
                elif "letter to shareholders" in nsec:
                    score += 0.5
            elif is_audit_q:
                if "independent auditor" in nsec or "corporate governance" in nsec:
                    score += 6.0
            elif is_hq_q:
                if "header" in nsec or "business overview" in nsec:
                    score += 5.0
        elif doc_type == "research_report":
            if tclass == "rr_peers" and "peer" not in q_lower:
                score *= 0.35
            if any(k in q_lower for k in ("rating", "target price")) and ("results review" in nsec or "investment summary" in nsec or "valuation" in nsec):
                score += 2.5
            if any(k in q_lower for k in ("forecast", "estimate")) and ("estimate" in nsec or "financial summary" in nsec or tclass == "rr_summary"):
                score += 3.0
        elif doc_type == "earnings_call":
            if "presentation" in nsec:
                score += 1.5

        scored.append((score, idx))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def _verify_evidence_sufficient(question: str, chunks: list[Document]) -> bool:
    """Task 3 (Layer 3): verify via LLM whether retrieved chunks actually contain the requested disclosure."""
    global _VERIFY_LLM
    if not chunks:
        return False
    with _PARSE_LOCK:
        if _VERIFY_LLM is None:
            _VERIFY_LLM = make_llm(temperature=0.0, thinking=False, max_tokens=16)
        llm = _VERIFY_LLM

    try:
        prompt = _VERIFY_PROMPT.format(context=format_context(chunks), question=question)
        resp = str(llm.invoke(prompt).content).strip()
        first_word = re.findall(r"[A-Za-z]+", resp)
        if first_word and first_word[0].upper() == "NO":
            return False
        return True
    except Exception:
        # Fail open to avoid false rejections on answerable questions.
        return True


def _retrieve_impl(
    index: Any,
    question: str,
    *,
    use_metadata_filter: bool = True,
    split_comparisons: bool = True,
    enhanced_lexical: bool = True,
    enable_rule_abstention: bool = False,
    enable_llm_abstention: bool = False,
) -> list[Document]:
    """Configurable retrieval pipeline supporting single-component ablation."""
    if not index or not index.get("chunks"):
        return []

    chunks: list[Document] = index["chunks"]
    all_idxs = list(range(len(chunks)))

    if not use_metadata_filter:
        scored = _score_candidates(
            index, all_idxs, question, {}, enhanced_lexical=enhanced_lexical, within_single_company=False
        )
        return [chunks[i] for _, i in scored[:MAX_RETRIEVED]]

    parsed = parse_query(question)
    companies: list[str] = parsed.get("companies") or []
    fiscal_year: int | None = parsed.get("fiscal_year")
    doc_type: str = parsed.get("doc_type") or "annual_report"

    # Resolve candidate pools per queried company
    company_pools: list[tuple[str, list[int], str | None]] = []
    for co in companies:
        ckey = company_key(co)
        pool, reason = _select_company_pool(index, ckey, doc_type, fiscal_year)
        company_pools.append((ckey, pool, reason))

    # Abstention Layers 1 & 2 (deterministic): unknown company or uncovered fiscal year
    if enable_rule_abstention:
        if company_pools and any(reason is not None for _, _, reason in company_pools):
            return []

    # Per-company split retrieval for multi-company comparison questions
    valid_pools = [(ckey, pool) for ckey, pool, _ in company_pools if pool]
    if split_comparisons and len(valid_pools) >= 2:
        per_company_ranked = [
            _score_candidates(
                index, pool, question, parsed, enhanced_lexical=enhanced_lexical, within_single_company=True
            )
            for _, pool in valid_pools
        ]
        selected_idxs: list[int] = []
        seen: set[int] = set()
        # Round-robin pick best chunks from each company so every company is well represented in top-5.
        max_depth = max(len(r) for r in per_company_ranked)
        for depth in range(max_depth):
            for ranked in per_company_ranked:
                if depth < len(ranked):
                    idx = ranked[depth][1]
                    if idx not in seen:
                        seen.add(idx)
                        selected_idxs.append(idx)
                        if len(selected_idxs) >= MAX_RETRIEVED:
                            break
            if len(selected_idxs) >= MAX_RETRIEVED:
                break
        result = [chunks[i] for i in selected_idxs[:MAX_RETRIEVED]]
    else:
        # Single-company or combined-pool retrieval
        combined_pool: list[int] = []
        for _, pool in valid_pools:
            combined_pool.extend(pool)

        within_single = len(valid_pools) == 1
        if not combined_pool:
            # Fallback when rule abstention is disabled: try any chunks of matched companies, else full corpus.
            for ckey, _, _ in company_pools:
                combined_pool.extend(index["by_company"].get(ckey, []))
            if not combined_pool:
                combined_pool = all_idxs
                within_single = False

        scored = _score_candidates(
            index, combined_pool, question, parsed, enhanced_lexical=enhanced_lexical, within_single_company=within_single
        )
        result = [chunks[i] for _, i in scored[:MAX_RETRIEVED]]

    # Abstention Layer 3 (semantic): verify retrieved chunks actually disclose the requested metric/fact
    if enable_llm_abstention and result:
        if not _verify_evidence_sufficient(question, result):
            return []

    return result


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    return _retrieve_impl(
        index,
        question,
        use_metadata_filter=True,
        split_comparisons=True,
        enhanced_lexical=True,
        enable_rule_abstention=True,
        enable_llm_abstention=True,
    )


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
