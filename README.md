# FTEC5660 Homework 4: Retrieval-Augmented Generation over Financial Reports

This repository contains my solution to FTEC5660 Individual Homework 04: building the parsing, chunking, indexing, lexical retrieval, and abstention pipeline in front of a fixed `deepseek-v4-flash` generator (`hw4.py`), together with the controlled ablation script (`ablation.py`).

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env

# Run the main evaluation pipeline (produces results.csv)
python3 hw4.py --data-folder public_test

# Reproduce the Task 5 ablation study (B0 -> V7)
python3 ablation.py --data-folder public_test
```

---

## Homework 4 solution

### Pipeline Architecture

```mermaid
flowchart TD
    A["Raw HTML Documents (40 files)"] --> B["Metadata Extractor (source, company, fiscal_year, doc_type, broker)"]
    A --> C["Structure-Aware HTML Parser"]
    C --> D["table_to_text (Row | Col: Value + Caption)"]
    C --> E["Section Narrative & Speaker-Bound Blocks"]
    B --> F["chunk_document (<=1500 chars + Contextual Header + Row-Boundary Table Split)"]
    D --> F
    E --> F
    F --> G["build_index: Global Lexical BM25 + Dynamic (company, doc_type, year) Maps"]

    Q["Analyst Question"] --> P["parse_query: deepseek-v4-flash JSON + Regex/Rule Guardrails (Cached)"]
    P --> R1{"Layer 1 & 2 Abstention: Known Company & Covered Year?"}
    G --> R1
    R1 -- "No (Unknown Company / Uncovered Year)" --> Z["Return [] -> Generator outputs NOT_FOUND"]
    R1 -- "Yes (Filtered Candidate Pool)" --> R2{"Multi-Company Comparison?"}
    R2 -- "Yes" --> R3["Per-Company Scoring + Round-Robin Top-5 Merge"]
    R2 -- "No" --> R4["Single-Pool Enhanced Lexical Scoring (BM25 + Synonyms + N-grams + Section/Table Boost)"]
    R3 --> V{"Layer 3 Abstention: LLM Evidence-Sufficiency Check"}
    R4 --> V
    V -- "NO (Undisclosed Metric)" --> Z
    V -- "YES (Sufficient Evidence)" --> OUT["Top-5 Chunks -> Fixed Generator (deepseek-v4-flash)"]
```

My pipeline separates structural preservation, metadata routing, lexical ranking, and abstention into clean stages without relying on embeddings or hardcoded corpus entities. First, `table_to_text` parses every `<table>` (handling `<caption>`, `<thead>`, `<tbody>`/`<tfoot>`, `<th scope="row">`, and `colspan` subsection headers) into self-contained `Row | Column: Value` lines under 400 characters so numerical cells never lose their row, year, or unit context. Second, `chunk_document` extracts `source`, `company`, `fiscal_year`, `doc_type`, and (for research reports) `broker` from the HTML header, strips navigation/TOC noise, keeps speaker labels attached to remarks in earnings calls, splits oversized tables (such as balance sheets) along row boundaries while repeating the caption and active subsection header, and prepends a concise contextual header (`Company | Doc Type Year [(Broker)] | Section`) to every chunk (`<= 1,500` chars). Third, `build_index` builds a global BM25Okapi index with financial-domain tokenization alongside dynamic `(company, doc_type, fiscal_year)` lookup maps inferred purely from the indexed corpus—never from hardcoded years or names. At query time, `parse_query` uses `deepseek-v4-flash` (cached across Task 2.2 and Task 2.3) paired with deterministic year and document-type guardrails to extract subject companies (excluding brokers and auditors), the target fiscal year, and the document type. Finally, `retrieve` routes queries to the exact company and mapped fiscal-year documents (e.g., mapping `Y-1` comparative requests to annual report `Y`, and `Y+1`/`Y+2` guidance or forecasts to earnings calls or research reports), splits top-5 slots round-robin across companies for comparisons, ranks candidates with enhanced lexical BM25 plus synonym expansion, exact n-gram matching, and financial table/section priors, and applies a three-layer abstention gate: deterministic rejection for unknown companies or uncovered years, followed by a lightweight `deepseek-v4-flash` evidence-sufficiency check that catches undisclosed metrics while keeping all answerable questions intact.

---

### Ablation Study (`public_test`)

Starting from the **B0 (Naive RAG)** baseline specified in the handout, each row below changes **one component** relative to the row directly above it. All variants were measured end-to-end on `public_test` (40 documents, 60 questions) using `ablation.py` with the exact scoring functions and fixed generator from `hw4.py`. The final variant (**V7**) uses `hw4.py` directly and matches the standalone `python3 hw4.py --data-folder public_test` run (`results.csv`: **75.00 / 75**, 68.6s total runtime, `$0.0256` total estimated cost).

| Variant | Single-Component Change (vs. Previous Row) | Chunks | T1.1 Table | T1.2 Doc | T2.2 Parse | T2.3 R@5 | T3 Kept / Rej | T4 Acc | Fact / Table / Comp / Unans | Est. Points (/75) | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **B0** | Naive RAG: `get_text()` + `RecursiveCharacterTextSplitter` + whitespace BM25 top-5 | 230 | 0.0% | 100.0% | 0.0% | 34.8% | 100% / 0% | 45.0% | 75% / 14% / 25% / 86% | **21.00** | 0.0184 |
| **V1** | + `table_to_text` & section-aware chunking (without contextual headers) | 883 | 100.0% | 100.0% | 0.0% | 23.9% | 100% / 0% | 40.0% | 67% / 14% / 0% / 93% | **28.00** | 0.0087 |
| **V2** | + Contextual chunk headers (`Company \| Doc Type Year [(Broker)] \| Section`) | 885 | 100.0% | 100.0% | 0.0% | 78.3% | 100% / 0% | 80.0% | 75% / 77% / 83% / 86% | **46.60** | 0.0102 |
| **V3** | + `parse_query` & dynamic metadata filtering (company, doc type, cross-year map) | 885 | 100.0% | 100.0% | 100.0% | 91.3% | 100% / 0% | 90.0% | 92% / 86% / 100% / 86% | **63.00** | 0.0133 |
| **V4** | + Per-company split retrieval (round-robin top-5) for comparison questions | 885 | 100.0% | 100.0% | 100.0% | 91.3% | 100% / 0% | 90.0% | 92% / 86% / 100% / 86% | **63.00** | 0.0133 |
| **V5** | + Enhanced lexical scoring (tokenizer, synonyms, n-gram & table/section priors) | 885 | 100.0% | 100.0% | 100.0% | 100.0% | 100% / 0% | 96.7% | 100% / 100% / 100% / 86% | **64.33** | 0.0175 |
| **V6** | + Rule-based abstention (unknown company & uncovered fiscal year -> `[]`) | 885 | 100.0% | 100.0% | 100.0% | 100.0% | 100% / 71% | 100.0% | 100% / 100% / 100% / 100% | **72.14** | 0.0149 |
| **V7** | + LLM evidence-sufficiency verification (final `hw4.py` / `results.csv`) | 885 | 100.0% | 100.0% | 100.0% | 100.0% | 100% / 100% | 100.0% | 100% / 100% / 100% / 100% | **75.00** | 0.0256 |

#### Why Each Change Helped (or Did Not)

- **B0 -> V1 (`+7.00 pts`, but R@5 dropped `34.8% -> 23.9%` and T4 Acc dropped `45.0% -> 40.0%`)**: This was the most revealing result in my experiments. Replacing `get_text()` with `table_to_text` immediately earned full marks on Task 1.1 (`0% -> 100%`, +8.00 pts), yet retrieval actually got *worse*—comparison accuracy even fell from 25% to 0%. The reason is straightforward once you inspect the raw HTML: financial tables inside annual reports do not contain the company's name or fiscal year inside the `<table>` element itself. In B0, coarse 1,500-character chunks occasionally bridged narrative paragraphs (which named the company) and an adjacent table; in V1, isolating clean tables stripped away that accidental company-name overlap under whole-corpus BM25.
- **V1 -> V2 (`+18.60 pts`, R@5 `23.9% -> 78.3%`, T4 Acc `40.0% -> 80.0%`)**: Adding a single-line contextual header (`Company | Doc Type Year [(Broker)] | Section`) to every chunk immediately resolved the table-entity decoupling problem. Table accuracy jumped from 14% to 77% and comparison accuracy surged from 0% to 83%. Including the research report's broker name in the header also fixed an otherwise subtle generator failure (`q035`), where the target-price chunk lacked the broker's name and caused the strict generator to reply `NOT_FOUND`.
- **V2 -> V3 (`+16.40 pts`, Parse `0% -> 100%`, R@5 `78.3% -> 91.3%`, T4 Acc `80.0% -> 90.0%`)**: Adding `parse_query` and metadata filtering delivered both the full 10 points for Task 2.2 and a +13.0 percentage-point leap in Recall@5. Restricting candidate pools to the exact company, document type, and mapped fiscal year eliminated cross-company interference between look-alike entities (e.g., *Northgate Robotics* vs. *Northgate Payments*; *Brightwater Energy* vs. *Brightwater Software*) and separated FY2024 vs. FY2025 executive/financial tables cleanly.
- **V3 -> V4 (`+0.00 pts` on `public_test`, kept as a structural safeguard)**: On `public_test`, per-company round-robin splitting produced no score change because V3 had already reached 100% on the 12 comparison questions once exact metadata filtering narrowed each comparison pool to just two documents (~40–46 chunks). Even though it showed zero delta on the public set, I deliberately kept V4 in the final pipeline: in general lexical retrieval, if one company's report repeats a metric term slightly more often than the other's, combined ranking can fill all 5 slots with a single company and starve the second company. Round-robin allocation guarantees at least 2 chunks per company at essentially zero latency cost.
- **V4 -> V5 (`+1.33 pts`, R@5 `91.3% -> 100.0%`, T4 Acc `90.0% -> 96.7%`)**: Replacing whitespace tokenization with clean alphanumeric/possessive-aware tokenization, `FY202x` splitting, light financial stemming/synonym expansion, n-gram phrase bonuses, and financial table/section priors closed all 4 remaining recall misses (`q016`, `q027`, `q040`, `q054`). All 46 answerable questions reached **100.0% Recall@5 and 100.0% answer accuracy**.
- **V5 -> V6 (`+7.81 pts`, T3 Rej `0% -> 71.4%`, T4 Acc `96.7% -> 100.0%`)**: Enabling deterministic abstention for unknown companies and uncovered fiscal years immediately rejected 10 of the 14 unanswerable questions (5 out-of-corpus companies + 5 uncovered years) with 0% false rejections on answerable questions. It also fixed the last 2 generator hallucinations (`q001` and `q044`), pushing end-to-end accuracy to 100% while actually *lowering* total API cost (`$0.0175 -> $0.0149`) because rejected queries skip the generator.
- **V6 -> V7 (`+2.86 pts`, T3 Rej `71.4% -> 100.0%`, Total `75.00 / 75`)**: Deterministic metadata rules cannot detect metrics that simply are not disclosed for an in-corpus company and year (`q019`, `q025`, `q033`, `q039`). Adding the Layer-3 `deepseek-v4-flash` evidence-sufficiency check caught all 4 undisclosed-metric queries while maintaining 100.0% retention on all 46 answerable questions, for an incremental cost of roughly `$0.01` across the full dataset.

---

### Error Analysis

Reviewing the failure cases observed across iterations clarified both how the final system works and where residual risks remain on the unseen private test set:

1. **Broken entity-table binding (V1)**: Separating financial tables from surrounding prose without repeating document metadata broke lexical retrieval for table and comparison questions. Contextual chunk headers directly solved this without altering any table cell text.
2. **Missing broker attribution across section boundaries (`q035`)**: In an early V2 prototype, `q035` (*"What 12-month target price does BuyFin Capital set for Kestrel Semiconductor's shares..."*) achieved a retrieval hit (`61.16` was in the top-5 chunks), yet the generator answered `NOT_FOUND`. Inspection of `doc_017.html` showed that `<div class="broker">BuyFin Capital...</div>` appeared before `<h2>`, so flushing chunks at `<h2>` left the target-price chunk with no mention of `BuyFin Capital`. Adding the document's own broker name into research-report chunk headers eliminated the mismatch cleanly.
3. **`FY202x` word-boundary bug in `parse_query` post-validation (caught during V3 development)**: My first deterministic year guardrail used `\b(20\d{2})\b`. Because `Y` and `2` are both word characters (`\w`), `FY2025` had no regex word boundary before `2025`, causing 37 `FY202x` questions to have their valid LLM-parsed year overwritten with `None` (temporarily dropping Task 2.2 to 79.4% and causing `q050`—FY2023 EMEA revenue—to retrieve the FY2025 report and read the wrong column). Fixing the regex to `(?:\bFY\s*|\b)(20\d{2})(?:[AE])?\b` restored Task 2.2 to 100.0% and immediately fixed `q050`.
4. **Morphological, punctuation, and prose-vs.-table collisions (`q016`, `q027`, `q040`, `q054` in V3/V4)**: Under whitespace BM25, punctuation glued to tokens (`headquartered?` vs. `Headquarters:`, `Software's` vs. `Software`) caused `q027` to miss the cover/overview chunk, while narrative discussions of inventory risk or margins outranked the exact balance sheet and income statement tables for `q016`, `q040`, and `q054`. V5's tokenizer, stemming, phrase bonuses, and table priors resolved all four.
5. **Near-name hallucinations before abstention (`q001`, `q044` in V5)**: Without entity-existence rejection, queries for non-existent companies (*Northgate Robotic Systems*, *Orchid Bay Resorts*) fell back to whole-corpus search and retrieved look-alike companies (*Northgate Robotics*, *Orchid Bay Hotels*), tricking the generator into returning real figures (`241.6`, `231.3`) for the wrong entities. Exact normalized `company_key` gating in V6 eliminated these hallucinations completely.
6. **Residual risks on the private test set**: Achieving 75/75 on `public_test` does not guarantee zero errors on unseen data. Two main risks remain: (a) if an unseen question uses unusual phrasing that confuses `parse_query` on a broker vs. subject company, an exact `company_key` check could falsely abstain; and (b) the Layer-3 LLM evidence verifier trades a small risk of false rejection on borderline wording against missing an undisclosed metric. To mitigate both, `parse_query` uses deterministic validation guardrails, `_verify_evidence_sufficient` explicitly accounts for `Y-1` comparative columns and multi-company comparisons and fails open on parsing/API errors, and all lookup structures (companies, years, brokers, `<tfoot>` table rows) are inferred dynamically from the corpus rather than hardcoded.

