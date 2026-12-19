# 🛡️ Agentic Insurance Claims Investigation Assistant

![Live demo of the deployed app: Document RAG, NL-to-SQL, Hybrid and Adaptive Retry](docs/demo.gif)

*Live demo of the deployed app*

An explainable decision-support assistant for insurance claim analysts. A **LangGraph** workflow routes each
question to **policy-document RAG**, **safe NL-to-SQL over SQLite**, **live web search (SerpAPI)** or a
**hybrid** path. It grades the evidence, **adaptively retries** when the evidence is weak, runs a
**Self-RAG check** on its own answer, and shows the whole execution path live in **Streamlit**.

> IITM Pravartak · Agentic AI Workflows · Batch-03 · Module 7 Mini Project · Sanjay Vk
> **Live app:** https://insurance-claims-sanjay.streamlit.app · **Repository:** https://github.com/SanjayVk731/insurance_claims_assistant
> All data in this project is synthetic. The assistant **never approves or rejects a claim**.

---

## 1. Architecture and data flow

![Architecture](docs/architecture.png)

(Source: `docs/architecture.dot`; also exported as `docs/architecture.svg`.) The diagram matches the code in
`core/graph.py` node-for-node.

| Step | Node | What it does |
|---|---|---|
| 1 | `receive_query` | Validates input, extracts/accepts a claim ID, loads the claim record, initialises state |
| 2 | `classify_and_route` | LLM router returns one of `document_rag`, `sql`, `web_search`, `hybrid` (rule-based fallback) |
| 3a | `document_retriever` | FAISS retrieval over policy/procedure PDFs (+ an uploaded claim PDF), with filename + page citations |
| 3b | `nl_to_sql` | Schema-aware LLM SQL → validator → read-only SQLite execution |
| 3c | `web_search` | SerpAPI wrapped as a LangChain tool; keeps title, URL, snippet, access date |
| 3d | `hybrid_retriever` | Combines RAG + SQL (+ web when external corroboration is needed) |
| 4 | `evidence_grader` | Relevance/completeness score (deterministic signals + LLM grade). Pass ≥ 0.55 |
| 5 | `adaptive_retry` | Rewrites the query, may change the route, switches to MMR with k=5, `retry_count += 1` |
| 6 | `answer_generator` | Writes an answer from the evidence only, with inline citations `[D1] [S1] [W1] [C1]` |
| 7 | `self_rag_checker` | Checks grounding, citation coverage, invalid citations, conflicts and decision language |
| 8 | `finalize_and_log` | Computes confidence, applies safe-failure wording if needed, writes `investigation_logs` |

**Mandatory conditional edges (all implemented)**
- `classify_and_route → document_retriever / nl_to_sql / web_search / hybrid_retriever`
- `evidence_grader → answer_generator` when evidence passes, otherwise `→ adaptive_retry`
- `adaptive_retry → selected retrieval node` while `retry_count < MAX_RETRIES (2)`
- `self_rag_checker → finalize_and_log` when grounded and safe, otherwise `→ adaptive_retry` or a **safe failure**

**Graph state** (`ClaimState`): `user_query, claim_id, route, retrieved_docs, sql_query, sql_result,
web_results, retry_count, evidence_score, final_answer`, plus working fields (`active_query, grade,
self_check, route_history, rewrites, trace, confidence`).

### Separation of LLM and tools
The LLM routes, rewrites, grades and writes. Python decides everything that must be deterministic: SQL
validation and execution, the retry limit, the pass threshold, citation checks, the safety rule and logging.
Every LLM step has an offline fallback, so the app still works (in a clearly labelled offline mode) when no API
key is set or the provider is rate-limited.

## 2. Tools

**Document RAG** (`core/rag.py`): `pypdf` page loading → LangChain `RecursiveCharacterTextSplitter`
(650/120, metadata `source`, `page`, `chunk_id`) → LangChain **FAISS** vector store. Embeddings are a local,
deterministic TF-IDF class implementing LangChain's `Embeddings` interface (no key, no download, same scores
every run). First attempt uses similarity search with k=3; the retry uses **MMR** with k=5, narrows to the
claim's own policy wording, and drops chunks that scored below the relevance floor (0.18).

**NL-to-SQL** (`core/tools.py`, `core/db.py`):
- Schema-aware prompt (tables, columns, allowed values, "last quarter" definition).
- **SELECT/WITH only**. `INSERT, UPDATE, DELETE, DROP, ALTER, PRAGMA, CREATE, ATTACH…`, multiple statements
  and comments are blocked.
- Table **and column names are validated** against the schema before execution. `investigation_logs` and
  `sqlite_*` are not queryable.
- Runs on a **read-only** SQLite connection (`mode=ro`), adds `LIMIT 50`, and handles empty results and
  errors gracefully. On an invalid LLM query it falls back to a safe template.
- The generated SQL is always shown next to its result, and answers quote the SQL output (`[S1]`).

**Web search**: SerpAPI (`engine=google`) is wrapped as a LangChain `@tool`. It's used only for
external/current facts. Query, titles, URLs, snippets and access date are displayed. Snippets are treated as
indicative, not proof. A missing key, HTTP 429 or a network error produce a friendly message and a safe path.

## 3. Synthetic data
- **SQLite** (`core/seed_data.py`, auto-seeded on first run): 8 customers, 8 policies, 25 claims (incl.
  CLM-1042), 22 payments, 3 historical investigation logs (new runs are appended).
- **Policy/procedure PDFs** (`data/policies/`, generated by `scripts/generate_policy_pdfs.py`): Home Shield
  property wording, Motor comprehensive wording, Natural Catastrophe & Flood endorsement, Claims
  Investigation SOP.

## 4. Router test matrix

| Test question | Expected route | Result (`python -m scripts.run_router_tests`) |
|---|---|---|
| What does policy POL-201 cover for accidental water damage? | Document RAG | `document_rag`, 0 retries, grade 0.78, Self-RAG pass |
| Total approved motor-claim amount by city? | NL-to-SQL | `sql`, 0 retries, grade 1.00, Self-RAG pass |
| Find public reports of severe weather near the incident. (CLM-1042) | Web Search | `web_search` (→ `hybrid` on retry if SerpAPI is unavailable) |
| Is CLM-1042 covered, and does external evidence support the event? | Hybrid | `hybrid`, grade 0.75, Self-RAG pass |
| Retrieved clause is irrelevant; try again. | Adaptive Retry | first grade fails (0.15 < 0.18) → rewrite + MMR → pass on retry 1 |

Saved outputs: `sample_output/router_matrix_results.json`, `sample_output/sample_trace_hybrid.json`,
`sample_output/sample_trace_adaptive_retry.json`. Each trace shows every graph stage, the evidence grade, the
Self-RAG result and the final cited answer.

Tests: `pytest -q` (33 tests: SQL safety, SQL self-correction, Self-RAG critique-and-revise, router matrix, retry trigger and limit, citations, safety rule,
web-unavailable path).

## 5. Streamlit app
- **Ask & Investigate**: question, optional claim ID, optional PDF upload, *Run Investigation*.
- **Live flow**: the six workflow stages update while the graph streams (`graph.stream(stream_mode="updates")`),
  with the current node, selected route, retry count and tool in use, plus a running log.
- **Answer**: final response, confidence, human-review warning, inline citations.
- **Evidence**: separate tabs for policy chunks, SQL query + result, web sources, and the claim record.
- **Trace & History**: full route trace, evidence grade, Self-RAG check, rewrites, and previous
  investigations from SQLite. The trace can be downloaded as JSON.
- Sidebar buttons run each router-matrix question.

### Screenshots (captured from the deployed app, Gemini + SerpAPI live)

| Route | Screenshot | What it shows |
|---|---|---|
| Document RAG | [`01_document_rag.jpg`](docs/screenshots/01_document_rag.jpg) | POL-201 water-damage clause with `[D1] [D3]` page citations, evidence grade 0.90, Self-RAG passed |
| NL-to-SQL | [`02_nl_to_sql_corrected.jpg`](docs/screenshots/02_nl_to_sql_corrected.jpg) | Generated SQL beside its result, answer quoted from the rows `[S1]` |
| Web Search | [`03_web_search.jpg`](docs/screenshots/03_web_search.jpg) | SerpAPI sources `[W2] [W3] [W4]` with the claim record `[C1]`; confidence capped at Medium because snippets are not proof |
| Hybrid | [`04_hybrid.jpg`](docs/screenshots/04_hybrid.jpg) | Policy wording + claim record + web reports combined; flags a date mismatch (reported 18 Sep, rain from 22 Sep) for human review |
| Adaptive retry | [`05_adaptive_retry.jpg`](docs/screenshots/05_adaptive_retry.jpg) | "Retrieved clause is irrelevant; try again" -> retry 1/2, query rewritten, MMR k=5, grade 0.99, Self-RAG passed |

### Agentic loops that run on the live app
- **NL-to-SQL self-correction.** If Gemini's SQL is blocked by the validator or fails in SQLite, the exact error is
  sent back to the model for up to two corrected attempts. Only after that does the deterministic template run.
  Every rejected attempt (SQL and error) is shown in the *SQL* evidence tab and recorded in the trace.
- **Self-RAG critique and revise.** The critic sees the same evidence the writer saw. If it fails the draft
  (invalid citation tags, uncited paragraphs, unsupported claims, decision language), that critique is passed to the
  next draft. If the draft still fails after the retry limit, the answer is labelled a safe failure.
- **Adaptive retry on weak evidence.** The query is rewritten, the route may change, retrieval switches to MMR with
  k=5, and the rewritten question is the one graded and answered. The limit is 2 retries.

## 6. Run locally
```bash
git clone https://github.com/SanjayVk731/insurance_claims_assistant && cd insurance_claims_assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add GEMINI_API_KEY and SERPAPI_API_KEY
streamlit run app.py          # SQLite is created and seeded automatically
pytest -q
```

## 7. Deploy (Streamlit Community Cloud)
1. Push this repo to GitHub.
2. In share.streamlit.io choose **Create app**, pick the repo, branch `main`, file `app.py`.
3. **Advanced settings → Secrets**: paste the contents of `secrets.toml.example` with real keys.
4. Deploy. The database seeds itself on first start, and keys are never committed.

## 8. Limitations, safe failure and human review
- **Decision support only.** The assistant never approves, rejects or promises payment. The answer prompt
  forbids it, the Self-RAG check scans for decision language, and every answer ends with a *Human review*
  line. Claims above INR 2,00,000, red flags or insufficient evidence always need a senior handler.
- **Safe failure.** If evidence stays weak after 2 retries, the answer is labelled insufficient and confidence
  is capped at 0.45. If the Self-RAG check still fails, the answer is prefixed with a safe-failure warning.
- **Retrieval.** TF-IDF embeddings are deterministic and free but weaker on paraphrases than neural
  embeddings. A small domain thesaurus and the retry's MMR step reduce this.
- **NL-to-SQL** may misread an ambiguous business question. The SQL is always displayed for the analyst to
  verify, and only read-only, validated queries can run.
- **Web evidence** depends on SerpAPI quota and on what is publicly indexed. Snippets are not proof.
- **Offline mode** (no LLM key) uses rules and templates. It's useful for demos and tests, but its answers are
  less fluent.
- All policies, customers and claims are fictional. Don't use real personal data.
