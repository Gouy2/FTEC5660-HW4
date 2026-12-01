"""Task 5 ablation study runner for FTEC5660 Homework 4.

Runs controlled single-change variants from B0 (Naive RAG) upward on public_test,
using the exact scoring functions and fixed generator from hw4.py.

Examples:
    python3 ablation.py --variants B0 V1 V2
    python3 ablation.py --show
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

load_dotenv(Path(__file__).resolve().with_name(".env"))

import hw4


# -----------------------------------------------------------------------------
# Shared baseline building blocks (B0, V1, V2)
# -----------------------------------------------------------------------------

def _b0_chunk_document(file_name: str, html: str) -> list[Document]:
    """B0: BeautifulSoup get_text() (no table_to_text) + RecursiveCharacterTextSplitter + required metadata."""
    soup = BeautifulSoup(html, "lxml")
    meta = hw4._extract_document_metadata(file_name, soup)
    req_meta = {k: meta[k] for k in ("source", "company", "fiscal_year", "doc_type")}
    for tag in soup.find_all(["style", "script"]):
        tag.decompose()
    text = soup.get_text("\n", strip=True)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=hw4.MAX_CHUNK_CHARS,
        chunk_overlap=150,
    )
    return [
        Document(page_content=piece, metadata=dict(req_meta))
        for piece in splitter.split_text(text)
        if piece.strip()
    ]


def _whitespace_tokens(text: str) -> list[str]:
    return text.lower().split()


def _bm25_naive_build_index(chunks: list[Document]) -> dict[str, Any]:
    tokenized = [_whitespace_tokens(c.page_content) for c in chunks]
    return {"chunks": chunks, "bm25": BM25Okapi(tokenized)}


def _bm25_naive_retrieve(index: dict[str, Any], question: str) -> list[Document]:
    scores = index["bm25"].get_scores(_whitespace_tokens(question))
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: hw4.MAX_RETRIEVED]
    return [index["chunks"][i] for i in top_idx]


def _no_parse_query(_question: str) -> dict:
    return {}


# -----------------------------------------------------------------------------
# Variant registry (each variant changes ONE component relative to the row above)
# -----------------------------------------------------------------------------

@dataclass
class Variant:
    name: str
    description: str
    use_table_to_text: bool
    chunk_fn: Callable[[str, str], list[Document]]
    parse_fn: Callable[[str], dict]
    build_index_fn: Callable[[list[Document]], Any]
    retrieve_fn: Callable[[Any, str], list[Document]]


VARIANTS: list[Variant] = [
    Variant(
        name="B0",
        description="Naive RAG: get_text() + RecursiveCharacterTextSplitter + whitespace BM25 top-5",
        use_table_to_text=False,
        chunk_fn=_b0_chunk_document,
        parse_fn=_no_parse_query,
        build_index_fn=_bm25_naive_build_index,
        retrieve_fn=_bm25_naive_retrieve,
    ),
    Variant(
        name="V1",
        description="+ table_to_text & section-aware chunking (no contextual headers)",
        use_table_to_text=True,
        chunk_fn=lambda f, h: hw4._chunk_document_impl(f, h, include_header=False),
        parse_fn=_no_parse_query,
        build_index_fn=_bm25_naive_build_index,
        retrieve_fn=_bm25_naive_retrieve,
    ),
    Variant(
        name="V2",
        description="+ contextual chunk headers (company | doc_type year | section)",
        use_table_to_text=True,
        chunk_fn=hw4.chunk_document,
        parse_fn=_no_parse_query,
        build_index_fn=_bm25_naive_build_index,
        retrieve_fn=_bm25_naive_retrieve,
    ),
    Variant(
        name="V3",
        description="+ parse_query & metadata filtering (company, doc_type, year mapping)",
        use_table_to_text=True,
        chunk_fn=hw4.chunk_document,
        parse_fn=hw4.parse_query,
        build_index_fn=hw4.build_index,
        retrieve_fn=lambda idx, q: hw4._retrieve_impl(
            idx, q, use_metadata_filter=True, split_comparisons=False, enhanced_lexical=False,
            enable_rule_abstention=False, enable_llm_abstention=False,
        ),
    ),
    Variant(
        name="V4",
        description="+ per-company split retrieval for comparison questions",
        use_table_to_text=True,
        chunk_fn=hw4.chunk_document,
        parse_fn=hw4.parse_query,
        build_index_fn=hw4.build_index,
        retrieve_fn=lambda idx, q: hw4._retrieve_impl(
            idx, q, use_metadata_filter=True, split_comparisons=True, enhanced_lexical=False,
            enable_rule_abstention=False, enable_llm_abstention=False,
        ),
    ),
    Variant(
        name="V5",
        description="+ enhanced lexical scoring (tokenizer, synonyms, phrase & section/table boost)",
        use_table_to_text=True,
        chunk_fn=hw4.chunk_document,
        parse_fn=hw4.parse_query,
        build_index_fn=hw4.build_index,
        retrieve_fn=lambda idx, q: hw4._retrieve_impl(
            idx, q, use_metadata_filter=True, split_comparisons=True, enhanced_lexical=True,
            enable_rule_abstention=False, enable_llm_abstention=False,
        ),
    ),
    Variant(
        name="V6",
        description="+ rule-based abstention (unknown company & uncovered fiscal year)",
        use_table_to_text=True,
        chunk_fn=hw4.chunk_document,
        parse_fn=hw4.parse_query,
        build_index_fn=hw4.build_index,
        retrieve_fn=lambda idx, q: hw4._retrieve_impl(
            idx, q, use_metadata_filter=True, split_comparisons=True, enhanced_lexical=True,
            enable_rule_abstention=True, enable_llm_abstention=False,
        ),
    ),
    Variant(
        name="V7",
        description="+ LLM evidence-sufficiency verification (final hw4.py)",
        use_table_to_text=True,
        chunk_fn=hw4.chunk_document,
        parse_fn=hw4.parse_query,
        build_index_fn=hw4.build_index,
        retrieve_fn=hw4.retrieve,
    ),
]


def _reset_usage() -> None:
    for tracker in (hw4.USAGE, hw4.GENERATOR_USAGE):
        tracker.llm_calls = 0
        tracker.llm_input_tokens = 0
        tracker.llm_output_tokens = 0


def evaluate_variant(variant: Variant, data_folder: Path, *, skip_generate: bool = False) -> dict[str, Any]:
    _reset_usage()
    corpus = hw4.load_corpus(data_folder / "corpus")
    questions = hw4.load_json(data_folder / "questions.json")
    ground_truth = hw4.load_json(data_folder / "ground_truth.json")
    docs_meta = hw4.load_json(data_folder / "docs.json")
    tables = hw4.load_json(data_folder / "tables.json")

    t0 = time.perf_counter()

    # Task 1.1
    if variant.use_table_to_text:
        t11 = sum(hw4.table_score(hw4.table_to_text(t["html"]), t) for t in tables) / len(tables)
    else:
        t11 = sum(
            hw4.table_score(BeautifulSoup(t["html"], "lxml").get_text("\n", strip=True), t)
            for t in tables
        ) / len(tables)

    # Task 1.2
    chunks_by_file = {f: variant.chunk_fn(f, html) for f, html in corpus.items()}
    problems = {f: hw4.document_problems(chunks_by_file[f], None, m, f) for f, m in docs_meta.items()}
    t12 = sum(not p for p in problems.values()) / len(problems)

    all_chunks = [
        c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
        if isinstance(c, Document) and len(c.page_content) <= hw4.MAX_CHUNK_CHARS
    ]

    # Task 2.2 (parallelized across questions for faster ablation runs)
    if variant.parse_fn is _no_parse_query:
        parsed = {qid: {} for qid in questions}
    else:
        hw4._PARSE_CACHE.clear()
        with ThreadPoolExecutor(max_workers=8) as pool:
            parsed = dict(zip(questions, pool.map(lambda qid: variant.parse_fn(questions[qid]), questions)))
    parse_mean = sum(hw4.parse_score(parsed[qid], ground_truth[qid]) for qid in questions) / len(questions)

    # Index & retrieve
    index = variant.build_index_fn(all_chunks)
    with ThreadPoolExecutor(max_workers=8) as pool:
        retrieved = dict(
            zip(questions, pool.map(lambda qid: variant.retrieve_fn(index, questions[qid])[: hw4.MAX_RETRIEVED], questions))
        )

    # Generate
    if skip_generate:
        answers = {qid: "" for qid in questions}
    else:
        with ThreadPoolExecutor(max_workers=8) as pool:
            answers = dict(zip(questions, pool.map(lambda qid: hw4.generate(questions[qid], retrieved[qid]), questions)))

    elapsed = time.perf_counter() - t0

    answerable = [qid for qid in questions if ground_truth[qid]["evidence"]]
    unanswerable = [qid for qid in questions if not ground_truth[qid]["evidence"]]

    non_empty = sum(bool(retrieved[qid]) for qid in answerable) / len(answerable)
    recall = sum(hw4.retrieval_hit(retrieved[qid], ground_truth[qid]) for qid in answerable) / len(answerable)
    kept = non_empty
    rejected = sum(not retrieved[qid] for qid in unanswerable) / len(unanswerable)
    accuracy = (
        0.0
        if skip_generate
        else sum(hw4.answer_correct(answers[qid], ground_truth[qid]) for qid in questions) / len(questions)
    )

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in ("fact", "table", "comparison", "unanswerable"):
        qids = [qid for qid in questions if ground_truth[qid]["category"] == cat]
        cat_acc = 0.0 if skip_generate else sum(hw4.answer_correct(answers[q], ground_truth[q]) for q in qids) / len(qids)
        if cat == "unanswerable":
            cat_rec = None
        else:
            cat_rec = sum(hw4.retrieval_hit(retrieved[q], ground_truth[q]) for q in qids) / len(qids)
        by_cat[cat] = {"accuracy": round(cat_acc, 4), "recall": None if cat_rec is None else round(cat_rec, 4)}

    pts = {
        "1.1": hw4.POINTS["1.1"] * t11,
        "1.2": hw4.POINTS["1.2"] * t12,
        "2.1": hw4.POINTS["2.1"] * non_empty,
        "2.2": hw4.POINTS["2.2"] * parse_mean,
        "2.3": hw4.POINTS["2.3"] * hw4.clip((recall - hw4.RECALL_ZERO) / (hw4.RECALL_FULL - hw4.RECALL_ZERO)),
        "3": hw4.POINTS["3"] * hw4.clip(kept + rejected - 1),
        "4": hw4.POINTS["4"] * accuracy,
    }
    total_pts = sum(pts.values())

    # Capture per-question diagnostics for error analysis
    missed_recall = [qid for qid in answerable if not hw4.retrieval_hit(retrieved[qid], ground_truth[qid])]
    wrong_answers = (
        []
        if skip_generate
        else [
            {
                "id": qid,
                "category": ground_truth[qid]["category"],
                "expected": ground_truth[qid]["answer"],
                "answer": answers[qid],
                "hit": hw4.retrieval_hit(retrieved[qid], ground_truth[qid]) if ground_truth[qid]["evidence"] else None,
            }
            for qid in sorted(questions)
            if not hw4.answer_correct(answers[qid], ground_truth[qid])
        ]
    )

    return {
        "name": variant.name,
        "description": variant.description,
        "num_chunks": len(all_chunks),
        "t11_table": round(t11, 4),
        "t12_chunk": round(t12, 4),
        "t22_parse": round(parse_mean, 4),
        "t23_recall5": round(recall, 4),
        "t3_kept": round(kept, 4),
        "t3_rejected": round(rejected, 4),
        "t4_accuracy": round(accuracy, 4),
        "by_category": by_cat,
        "points": {k: round(v, 2) for k, v in pts.items()},
        "total_points": round(total_pts, 2),
        "your_usage": hw4.USAGE.summary(),
        "generator_usage": hw4.GENERATOR_USAGE.summary(),
        "seconds": round(elapsed, 2),
        "missed_recall_ids": missed_recall,
        "wrong_answers": wrong_answers,
    }


def print_markdown_table(results: dict[str, dict[str, Any]]) -> None:
    print("\n| Variant | Change | Chunks | T1.1 | T2.2 Parse | T2.3 R@5 | T3 Kept/Rej | T4 Acc | Fact / Table / Comp / Unans | Points (/75) | Cost ($) |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |")
    for name, r in results.items():
        bc = r["by_category"]
        cat_str = (
            f"{bc['fact']['accuracy']:.0%} / {bc['table']['accuracy']:.0%} / "
            f"{bc['comparison']['accuracy']:.0%} / {bc['unanswerable']['accuracy']:.0%}"
        )
        cost = r["your_usage"]["cost_usd"] + r["generator_usage"]["cost_usd"]
        print(
            f"| **{name}** | {r['description']} | {r['num_chunks']} | {r['t11_table']:.1%} | "
            f"{r['t22_parse']:.1%} | {r['t23_recall5']:.1%} | "
            f"{r['t3_kept']:.0%}/{r['t3_rejected']:.0%} | {r['t4_accuracy']:.1%} | "
            f"{cat_str} | **{r['total_points']:.2f}** | {cost:.4f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 5 ablation study on public_test")
    parser.add_argument("--data-folder", default="public_test")
    parser.add_argument("--results-file", default="ablation_results.json")
    parser.add_argument("--variants", nargs="*", help="Subset of variant names to run (default: all)")
    parser.add_argument("--no-generate", action="store_true", help="Skip generator LLM calls (retrieval-only)")
    parser.add_argument("--show", action="store_true", help="Print saved table without running")
    args = parser.parse_args()

    results_path = Path(args.results_file)
    saved: dict[str, dict[str, Any]] = {}
    if results_path.exists():
        saved = json.loads(results_path.read_text(encoding="utf-8"))

    if args.show:
        print_markdown_table(saved)
        return

    selected = VARIANTS
    if args.variants:
        wanted = set(args.variants)
        selected = [v for v in VARIANTS if v.name in wanted]

    data_folder = Path(args.data_folder)
    for variant in selected:
        print(f"\n>>> Running {variant.name}: {variant.description}")
        res = evaluate_variant(variant, data_folder, skip_generate=args.no_generate)
        saved[variant.name] = res
        print(
            f"    R@5={res['t23_recall5']:.1%} | Acc={res['t4_accuracy']:.1%} | "
            f"Kept/Rej={res['t3_kept']:.0%}/{res['t3_rejected']:.0%} | "
            f"Points={res['total_points']:.2f}/75 | Time={res['seconds']:.1f}s"
        )

    # Preserve canonical variant order in saved JSON
    ordered = {v.name: saved[v.name] for v in VARIANTS if v.name in saved}
    for k, v in saved.items():
        if k not in ordered:
            ordered[k] = v
    results_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    print_markdown_table(ordered)


if __name__ == "__main__":
    main()
