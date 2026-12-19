"""LangGraph workflow for the Agentic Insurance Claims Investigation Assistant.

receive_query -> classify_and_route -> {document_retriever | nl_to_sql | web_search | hybrid_retriever}
-> evidence_grader -> (answer_generator | adaptive_retry -> retrieval node again, up to MAX_RETRIES)
-> answer_generator -> self_rag_checker -> (finalize_and_log | adaptive_retry | safe failure)

The LLM routes, rewrites, grades and writes; Python enforces SQL safety, retry limits, citation checks
and the decision-support safety rule. Every LLM step has a deterministic offline fallback.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from . import db
from .llm import LLM, LLMUnavailable
from .rag import PolicyIndex, policy_file_for
from .tools import WebSearchUnavailable, nl_to_sql, serpapi_search

MAX_RETRIES = 2
PASS_THRESHOLD = 0.55
DOC_RELEVANCE_MIN = 0.18
ROUTES = ("document_rag", "sql", "web_search", "hybrid")
ROUTE_NODE = {"document_rag": "document_retriever", "sql": "nl_to_sql", "web_search": "web_search",
              "hybrid": "hybrid_retriever"}


class ClaimState(TypedDict, total=False):
    # required minimum state (brief section 5)
    user_query: str
    claim_id: Optional[str]
    route: str
    retrieved_docs: list[dict]
    sql_query: str
    sql_result: dict
    web_results: list[dict]
    retry_count: int
    evidence_score: float
    final_answer: str
    # additional working state
    active_query: str
    previous_query: str
    excluded_chunks: list[int]
    claim_record: Optional[dict]
    route_reason: str
    strategy: str
    top_k: int
    web_error: str
    web_attempted: bool
    grade: dict
    self_check: dict
    critique: str
    insufficient: bool
    confidence: float
    confidence_label: str
    human_review: bool
    route_history: list[str]
    rewrites: list[str]
    trace: list[dict]
    llm_notes: list[str]
    log_id: int
    error: str


@dataclass
class Context:
    llm: LLM
    index: PolicyIndex
    serpapi_key: str = ""


def _trace(state: ClaimState, node: str, status: str, detail: str, **extra: Any) -> list[dict]:
    entry = {"node": node, "status": status, "detail": detail, "route": state.get("route", ""),
             "retry_count": state.get("retry_count", 0), **extra}
    return list(state.get("trace", [])) + [entry]


def _note(state: ClaimState, msg: str) -> list[str]:
    notes = list(state.get("llm_notes", []))
    if msg and msg not in notes:
        notes.append(msg)
    return notes


# ====================================================================== routing logic
ROUTER_SYSTEM = """You are the router of an insurance claims investigation assistant.
Choose exactly one route for the analyst's question:
- "document_rag": the answer is in policy wording, endorsements or procedures (coverage, clauses, exclusions,
  deductibles, required evidence, process).
- "sql": the answer needs counts, totals, lists or comparisons from claim/policy/payment/customer records.
- "web_search": the answer needs current or public external facts (weather events, news, regulations).
- "hybrid": the question needs two or more of the above together (e.g. is a specific claim covered AND does
  external evidence support it; compare a claim with history AND check policy requirements).
Return JSON: {"route": "...", "reason": "one short sentence"}"""

WEB_WORDS = r"weather|rainfall|heavy rain|cyclone report|public(ly)? report|news|regulat|irdai|external|imd|storm warning|reported (severe|heavy)"
SQL_WORDS = r"how many|total|count|sum|average|avg|by city|per city|amount|list (all|the)? ?claims|trend|payments?|highest|lowest|number of"
DOC_WORDS = r"cover|clause|policy wording|exclusion|deductible|endorsement|what does|procedure|evidence (is )?required|condition"
RETRY_WORDS = r"irrelevant|try again|not relevant|wrong clause|find better"


def offline_route(query: str, claim_id: str | None) -> tuple[str, str]:
    q = query.lower()
    web, sql, doc = (bool(re.search(p, q)) for p in (WEB_WORDS, SQL_WORDS, DOC_WORDS))
    has_claim = bool(claim_id) or bool(re.search(r"clm-\d{4}", q))
    if re.search(RETRY_WORDS, q):
        return "document_rag", "User flagged the previous retrieval as irrelevant, so policy retrieval is redone."
    if (doc and web) or (has_claim and re.search(r"cover", q) and (web or "support" in q)) or \
            (re.search(r"similar|compare", q) and (doc or "missing evidence" in q)):
        return "hybrid", "Needs policy wording plus claim records and/or external evidence."
    if web and not sql:
        return "web_search", "Needs current public information from outside the insurer's systems."
    if sql and not doc:
        return "sql", "Needs aggregate or record-level data from the claims database."
    if doc:
        return "document_rag", "Answer should come from policy wording or procedure documents."
    if has_claim:
        return "hybrid", "Claim-specific question: combine claim record with policy wording."
    return "document_rag", "Default to policy documents for general questions."


# ====================================================================== graph construction
def build_graph(ctx: Context):
    llm = ctx.llm

    # ------------------------------------------------------------ 1. receive_query
    def receive_query(state: ClaimState) -> dict:
        query = (state.get("user_query") or "").strip()
        claim_id = (state.get("claim_id") or "").strip().upper() or None
        if not claim_id:
            m = re.search(r"CLM-\d{4}", query, re.I)
            claim_id = m.group(0).upper() if m else None
        if not query:
            return {"error": "Please enter a question.", "trace": _trace(state, "receive_query", "failed",
                                                                         "Empty question")}
        if len(query) > 1200:
            query = query[:1200]
        record = db.get_claim(claim_id) if claim_id else None
        detail = "Input validated"
        if claim_id and not record:
            detail += f"; claim {claim_id} not found in database"
        elif record:
            detail += f"; claim {claim_id} on {record['policy_id']} ({record['policy_type']}) loaded"
        active = query
        if re.search(RETRY_WORDS, query, re.I) and state.get("previous_query"):
            detail += "; retry request refers to the previous question"
        return {"user_query": query, "claim_id": claim_id, "claim_record": record, "active_query": active,
                "retry_count": 0, "route_history": [], "rewrites": [], "excluded_chunks":
                    list(state.get("excluded_chunks", [])), "strategy": "similarity", "top_k": 3,
                "retrieved_docs": [], "sql_query": "", "sql_result": {}, "web_results": [], "web_error": "", "web_attempted": False,
                "llm_notes": [], "trace": _trace(state, "receive_query", "completed", detail)}

    # ------------------------------------------------------------ 2. classify_and_route
    def classify_and_route(state: ClaimState) -> dict:
        q, cid = state["user_query"], state.get("claim_id")
        method = "llm"
        notes = state.get("llm_notes", [])
        if re.search(RETRY_WORDS, q, re.I):
            route, reason = offline_route(q, cid)
            method = "rule (explicit retry request)"
        else:
            try:
                out = llm.json(ROUTER_SYSTEM, f"Question: {q}\nClaim ID provided: {cid or 'none'}")
                route = str(out.get("route", "")).strip().lower()
                reason = str(out.get("reason", ""))
                if route not in ROUTES:
                    route, reason = offline_route(q, cid)
                    method = "rule (LLM returned an unknown route)"
            except LLMUnavailable as exc:
                route, reason = offline_route(q, cid)
                method = "offline rules"
                notes = _note(state, str(exc))
        return {"route": route, "route_reason": reason, "route_history": [route], "llm_notes": notes,
                "trace": _trace({**state, "route": route}, "classify_and_route", "completed",
                                f"Route = {route} via {method}: {reason}")}

    # ------------------------------------------------------------ retrieval helpers
    def _doc_retrieve(state: ClaimState) -> list[dict]:
        query = state.get("active_query") or state["user_query"]
        record = state.get("claim_record")
        src = None
        if record and state.get("retry_count", 0) > 0:
            src = policy_file_for(record.get("policy_type"))  # narrow to the claim's own wording on retry
        hits = ctx.index.search(query, k=state.get("top_k", 3) + len(state.get("excluded_chunks", [])),
                                strategy=state.get("strategy", "similarity"), source_filter=src)
        hits = [h for h in hits if h["chunk_id"] not in set(state.get("excluded_chunks", []))]
        hits = hits[: state.get("top_k", 3)]
        if record and record.get("incident_type") == "flood" or re.search(r"flood", query, re.I):
            extra = ctx.index.search("flood endorsement deductible second flood claim surveyor", k=1)
            hits += [e for e in extra if e["chunk_id"] not in {h["chunk_id"] for h in hits}]
        for i, h in enumerate(hits, 1):
            h["cite"] = f"D{i}"
        return hits

    def _sql(state: ClaimState) -> dict:
        prev_err = state.get("sql_result", {}).get("error", "") if state.get("retry_count") else ""
        res = nl_to_sql(state.get("active_query") or state["user_query"], llm, state.get("claim_id"), prev_err)
        res["cite"] = "S1"
        return res

    def _web_query(state: ClaimState) -> str:
        rec = state.get("claim_record")
        base = state.get("active_query") or state["user_query"]
        if rec:
            return f"heavy rain flooding {rec['location']} {rec['incident_date']} weather report"
        return base

    def _web(state: ClaimState) -> tuple[list[dict], str, str]:
        query = _web_query(state)
        try:
            results = serpapi_search(query, ctx.serpapi_key)
            for i, r in enumerate(results, 1):
                r["cite"] = f"W{i}"
            return results, "", query
        except WebSearchUnavailable as exc:
            return [], str(exc), query

    # ------------------------------------------------------------ 3a. document_retriever
    def document_retriever(state: ClaimState) -> dict:
        docs = _doc_retrieve(state)
        best = max((d["score"] for d in docs), default=0.0)
        return {"retrieved_docs": docs, "trace": _trace(state, "document_retriever", "completed",
                f"{len(docs)} policy chunks (strategy={state.get('strategy')}, best relevance={best:.2f})",
                tool="FAISS policy retriever", query=state.get("active_query"))}

    # ------------------------------------------------------------ 3b. nl_to_sql
    def nl_to_sql_node(state: ClaimState) -> dict:
        res = _sql(state)
        status = "completed" if res["ok"] else "failed"
        detail = (f"{len(res['rows'])} row(s) via {res.get('generated_by')}" if res["ok"]
                  else res["error"])
        if res.get("attempts"):
            detail += " | blocked/failed attempts: " + "; ".join(
                f"#{a['attempt']}: {a['error'][:90]}" for a in res["attempts"])
        return {"sql_query": res.get("sql", ""), "sql_result": res,
                "trace": _trace(state, "nl_to_sql", status, detail, tool="SQLite read-only", sql=res.get("sql"))}

    # ------------------------------------------------------------ 3c. web_search
    def web_search_node(state: ClaimState) -> dict:
        results, err, query = _web(state)
        return {"web_results": results, "web_error": err, "web_attempted": True,
                "trace": _trace(state, "web_search", "completed" if results else "failed",
                                err or f"{len(results)} web result(s)", tool="SerpAPI", query=query)}

    # ------------------------------------------------------------ 3d. hybrid
    def hybrid_retriever(state: ClaimState) -> dict:
        docs = _doc_retrieve(state)
        res = _sql(state)
        q = (state.get("active_query") or state["user_query"]).lower()
        want_web = bool(re.search(WEB_WORDS + r"|support|event|corroborat", q)) or \
            (state.get("claim_record") or {}).get("incident_type") in {"flood", "storm", "water_damage"}
        web, err, wq = (_web(state) if want_web else ([], "Web search not needed for this question.", ""))
        best = max((d["score"] for d in docs), default=0.0)
        detail = (f"{len(docs)} policy chunks (best {best:.2f}); SQL {'ok' if res['ok'] else 'failed'} "
                  f"({len(res['rows'])} rows); web {len(web)} result(s)")
        return {"retrieved_docs": docs, "sql_query": res.get("sql", ""), "sql_result": res, "web_results": web,
                "web_error": err if want_web else "", "web_attempted": want_web,
                "trace": _trace(state, "hybrid_retriever", "completed", detail,
                                tool="FAISS + SQLite + SerpAPI", sql=res.get("sql"), query=wq)}

    # ------------------------------------------------------------ 4. evidence_grader
    GRADER_SYSTEM = """You grade evidence collected for an insurance analyst's question.
Judge only whether the evidence is relevant to the question and complete enough to answer it.
Return JSON: {"relevance": 0-1, "completeness": 0-1, "reason": "one sentence", "missing": ["..."]}"""

    def evidence_grader(state: ClaimState) -> dict:
        route = state["route"]
        docs, sql, web = state.get("retrieved_docs", []), state.get("sql_result", {}), state.get("web_results", [])
        parts = []
        if route in ("document_rag", "hybrid"):
            best = max((d["score"] for d in docs), default=0.0)
            parts.append(min(1.0, best / 0.30))  # TF-IDF cosine ~0.3 = strong match
        if route in ("sql", "hybrid"):
            parts.append(1.0 if sql.get("ok") and sql.get("rows") else (0.3 if sql.get("ok") else 0.0))
        if route == "web_search":
            parts.append(1.0 if web else 0.0)
        elif route == "hybrid" and state.get("web_attempted"):
            parts.append(1.0 if web else 0.4)  # missing web evidence weakens, but does not sink, a hybrid answer
        deterministic = sum(parts) / len(parts) if parts else 0.0
        reason, missing, llm_score = "", [], None
        try:
            ev = _evidence_block(state, limit=5000)
            out = llm.json(GRADER_SYSTEM, f"Question: {_question(state)}\n\nEvidence:\n{ev}")
            llm_score = (float(out.get("relevance", 0)) + float(out.get("completeness", 0))) / 2
            reason, missing = str(out.get("reason", "")), list(out.get("missing", []))[:5]
        except (LLMUnavailable, ValueError, TypeError) as exc:
            if isinstance(exc, LLMUnavailable):
                state = {**state, "llm_notes": _note(state, str(exc))}
        score = round(deterministic if llm_score is None else 0.5 * deterministic + 0.5 * llm_score, 3)
        best_doc = max((d["score"] for d in docs), default=0.0)
        hard_fail = (route == "document_rag" and best_doc < DOC_RELEVANCE_MIN) or \
                    (route == "sql" and not sql.get("ok")) or (route == "web_search" and not web)
        passed = score >= PASS_THRESHOLD and not hard_fail
        if not reason:
            reason = ("Evidence is relevant and sufficient." if passed else
                      "Evidence is weak: " + ", ".join(filter(None, [
                          f"best clause relevance {best_doc:.2f} < {DOC_RELEVANCE_MIN}" if route in
                          ("document_rag", "hybrid") and best_doc < DOC_RELEVANCE_MIN else "",
                          f"SQL error ({sql.get('error')})" if route in ("sql", "hybrid") and sql and not
                          sql.get("ok") else "",
                          f"no web results ({state.get('web_error') or 'empty'})" if route == "web_search"
                          and not web else ""])) or "overall score below threshold")
        grade = {"score": score, "deterministic": round(deterministic, 3), "llm": llm_score, "passed": passed,
                 "reason": reason, "missing": missing, "threshold": PASS_THRESHOLD}
        return {"evidence_score": score, "grade": grade, "llm_notes": state.get("llm_notes", []),
                "trace": _trace(state, "evidence_grader", "passed" if passed else "retry",
                                f"score {score:.2f} (threshold {PASS_THRESHOLD}); {reason}")}

    def after_grading(state: ClaimState) -> Literal["answer_generator", "adaptive_retry"]:
        if state["grade"]["passed"]:
            return "answer_generator"
        return "adaptive_retry" if state.get("retry_count", 0) < MAX_RETRIES else "answer_generator"

    # ------------------------------------------------------------ 5. adaptive_retry
    REWRITE_SYSTEM = """The first retrieval for an insurance question returned weak evidence.
Rewrite the question into a better search query (use policy terminology), and choose the best route:
"document_rag", "sql", "web_search" or "hybrid".
Return JSON: {"rewritten_query": "...", "route": "...", "why_first_failed": "one sentence"}"""

    def adaptive_retry(state: ClaimState) -> dict:
        n = state.get("retry_count", 0) + 1
        route = state["route"]
        rec = state.get("claim_record")
        base = state["user_query"]
        if re.search(RETRY_WORDS, base, re.I) and state.get("previous_query"):
            base = state["previous_query"]
        new_query, new_route, why = base, route, state.get("grade", {}).get("reason", "")
        try:
            out = llm.json(REWRITE_SYSTEM, f"Original question: {base}\nRoute used: {route}\n"
                           f"Grader: {why}\nClaim: {_claim_line(rec)}")
            new_query = str(out.get("rewritten_query") or base)
            if str(out.get("route", "")).lower() in ROUTES:
                new_route = str(out["route"]).lower()
            why = str(out.get("why_first_failed") or why)
        except LLMUnavailable:
            extra = []
            if rec:
                extra += [rec["incident_type"].replace("_", " "), rec["policy_type"], "policy cover exclusions"]
                if route == "document_rag" and rec:
                    new_route = "hybrid"
            if route == "web_search" and not state.get("web_results"):
                new_route = "hybrid" if rec else "document_rag"
            new_query = " ".join([base] + extra)
        excluded = list(state.get("excluded_chunks", []))
        if route in ("document_rag", "hybrid"):
            excluded += [d["chunk_id"] for d in state.get("retrieved_docs", [])
                         if d["score"] < DOC_RELEVANCE_MIN]
        detail = f"Retry {n}/{MAX_RETRIES}: rewrote query to '{new_query[:120]}'"
        if new_route != route:
            detail += f"; route changed {route} -> {new_route}"
        detail += "; strategy -> MMR, k=5"
        return {"retry_count": n, "active_query": new_query, "route": new_route, "strategy": "mmr", "top_k": 5,
                "excluded_chunks": excluded, "rewrites": list(state.get("rewrites", [])) + [new_query],
                "route_history": list(state.get("route_history", [])) + [new_route],
                "trace": _trace({**state, "retry_count": n, "route": new_route}, "adaptive_retry", "completed",
                                detail, why_first_failed=why)}

    def after_retry(state: ClaimState) -> str:
        return ROUTE_NODE[state["route"]]

    # ------------------------------------------------------------ 6. answer_generator
    ANSWER_SYSTEM = """You are a decision-support assistant for insurance claim analysts.
Answer ONLY from the evidence blocks provided. Every factual sentence must end with one or more citation tags
exactly as given, e.g. [D1], [S1], [W2], [C1]. Quote the key policy clause when coverage is asked.
Never approve or reject a claim and never say a claim "will be paid"; instead state what the evidence supports,
what is missing, and that a human claims handler must review. If evidence is insufficient, say so plainly.
Treat web snippets as indicative, not proof. Use short paragraphs or bullets. End with a line starting
"Human review:" explaining what a handler must check."""

    def answer_generator(state: ClaimState) -> dict:
        insufficient = not state.get("grade", {}).get("passed", False)
        evidence = _evidence_block(state)
        notes = state.get("llm_notes", [])
        try:
            user = (f"Question: {_question(state)}\n"
                    + (f"(Original user request: {state['user_query']})\n" if _question(state) != state["user_query"] else "")
                    + f"Claim ID: {state.get('claim_id') or 'none'}\n"
                    f"Evidence grade: {state.get('evidence_score', 0):.2f} "
                    f"({'INSUFFICIENT - say so' if insufficient else 'sufficient'})\n\nEvidence:\n{evidence}")
            if state.get("critique") and state.get("final_answer"):
                user += (f"\n\nYour previous draft FAILED the Self-RAG check. Problems: {state['critique']}\n"
                         f"Previous draft:\n{state['final_answer']}\n"
                         "Write a corrected answer: delete or rephrase every unsupported claim, put a citation tag "
                         "from the evidence at the end of EVERY paragraph or bullet, keep it concise.")
            answer = llm.text(ANSWER_SYSTEM, user).strip()
            method = "llm"
        except LLMUnavailable as exc:
            answer, method = _offline_answer(state, insufficient), "offline template"
            notes = _note(state, str(exc))
        return {"final_answer": answer, "insufficient": insufficient, "llm_notes": notes,
                "trace": _trace(state, "answer_generator", "completed",
                                f"Answer {'revised from Self-RAG critique' if state.get('critique') else 'drafted'} ({method})"
                                f"{' with insufficient-evidence warning' if insufficient else ''}")}

    # ------------------------------------------------------------ 7. self_rag_checker
    CHECK_SYSTEM = """You verify a draft answer against its evidence (Self-RAG critique).
Return JSON: {"grounded": true/false, "unsupported_claims": ["..."], "conflicts": ["..."],
"citation_coverage": 0-1, "confidence": 0-1, "note": "one sentence"}"""

    def self_rag_checker(state: ClaimState) -> dict:
        answer = state.get("final_answer", "")
        valid = _valid_cites(state)
        used = set(re.findall(r"\[([DSWC]\d+)\]", answer))
        bad = sorted(used - valid)
        # coverage is measured per paragraph / bullet (quoted clauses contain many sentences)
        sentences = [s for s in re.split(r"\n+", answer)
                     if len(s.strip()) > 25 and not s.strip().lstrip("*-• ").lower().startswith(
                         ("human review", "note", "#", "safe failure"))]
        cited = [s for s in sentences if re.search(r"\[[DSWC]\d+\]", s)]
        coverage = len(cited) / len(sentences) if sentences else 0.0
        decision = re.search(r"\b(i|we) (hereby )?(approve|reject)\b|\bclaim (is|has been|should be) "
                             r"(approved|rejected)\b|\bwill be paid\b|\bapprove (the|this) claim\b", answer, re.I)
        has_review = "human review" in answer.lower()
        llm_check = None
        try:
            out = llm.json(CHECK_SYSTEM, f"Question: {_question(state)}\n\nEvidence:\n"
                           f"{_evidence_block(state)}\n\nDraft answer:\n{answer}")
            llm_check = {k: out.get(k) for k in ("grounded", "unsupported_claims", "conflicts",
                                                  "citation_coverage", "confidence", "note")}
        except LLMUnavailable:
            pass
        grounded = (not bad and coverage >= 0.6 and bool(used) and
                    (llm_check is None or llm_check.get("grounded") is not False))
        safe = not decision and has_review
        passed = grounded and safe
        llm_conf = float(llm_check.get("confidence") or 0.6) if llm_check else 0.7
        score = round((0.5 * coverage + 0.5 * llm_conf) if passed else 0.3 * coverage, 3)
        problems = []
        if bad:
            problems.append(f"invalid citation tags {bad} (use only tags present in the evidence)")
        uncited = [s_.strip()[:80] for s_ in sentences if s_ not in cited]
        if uncited:
            problems.append("paragraphs/bullets without a citation tag: " + " | ".join(uncited[:3]))
        if llm_check and llm_check.get("unsupported_claims"):
            problems.append("claims the critic could not find in the evidence: "
                            + "; ".join(map(str, llm_check["unsupported_claims"][:3])))
        if llm_check and llm_check.get("conflicts"):
            problems.append("conflicts: " + "; ".join(map(str, llm_check["conflicts"][:2])))
        if decision:
            problems.append("remove any approve/reject/payment language")
        if not has_review:
            problems.append('end with a line starting "Human review:"')
        critique = "; ".join(problems)
        check = {"passed": passed, "grounded": grounded, "safe": safe, "citation_coverage": round(coverage, 2),
                 "invalid_citations": bad, "decision_language": bool(decision), "has_human_review": has_review,
                 "llm": llm_check, "score": score}
        detail = (f"Grounded={grounded}, citation coverage {coverage:.0%}, safety={'ok' if safe else 'FAILED'}"
                  + (f", invalid citations {bad}" if bad else ""))
        if not passed and critique:
            detail += f" | critique for revision: {critique[:200]}"
        return {"self_check": check, "critique": "" if passed else critique,
                "trace": _trace(state, "self_rag_checker", "passed" if passed else "failed", detail)}

    def after_check(state: ClaimState) -> Literal["finalize_and_log", "adaptive_retry"]:
        if state["self_check"]["passed"] or state.get("retry_count", 0) >= MAX_RETRIES:
            return "finalize_and_log"
        return "adaptive_retry"

    # ------------------------------------------------------------ 8. finalize_and_log
    def finalize_and_log(state: ClaimState) -> dict:
        check = state.get("self_check", {})
        answer = state.get("final_answer", "")
        if not check.get("passed"):
            if not check.get("safe"):
                answer = re.sub(r"(?i)\bclaim (is|has been|should be) (approved|rejected)\b",
                                "claim requires a human decision", answer)
            answer = ("**Safe failure: the evidence or the draft answer did not pass verification. "
                      "Do not rely on this without human review.**\n\n" + answer)
            if "human review" not in answer.lower():
                answer += "\n\nHuman review: a senior claims handler must verify coverage and evidence."
        conf = round(0.6 * float(state.get("evidence_score") or 0) + 0.4 * float(check.get("score") or 0), 2)
        if state.get("insufficient"):
            conf = min(conf, 0.45)
        label = "High" if conf >= 0.75 else "Medium" if conf >= 0.5 else "Low"
        final = {**state, "final_answer": answer, "confidence": conf,
                 "trace": _trace(state, "finalize_and_log", "completed",
                                 f"Answer ready; confidence {conf:.2f} ({label}); logged to SQLite")}
        log_id = db.log_investigation(final)
        return {"final_answer": answer, "confidence": conf, "confidence_label": label, "human_review": True,
                "log_id": log_id, "trace": final["trace"]}

    # ------------------------------------------------------------ wiring
    g = StateGraph(ClaimState)
    g.add_node("receive_query", receive_query)
    g.add_node("classify_and_route", classify_and_route)
    g.add_node("document_retriever", document_retriever)
    g.add_node("nl_to_sql", nl_to_sql_node)
    g.add_node("web_search", web_search_node)
    g.add_node("hybrid_retriever", hybrid_retriever)
    g.add_node("evidence_grader", evidence_grader)
    g.add_node("adaptive_retry", adaptive_retry)
    g.add_node("answer_generator", answer_generator)
    g.add_node("self_rag_checker", self_rag_checker)
    g.add_node("finalize_and_log", finalize_and_log)

    g.add_edge(START, "receive_query")
    g.add_conditional_edges("receive_query", lambda s: END if s.get("error") else "classify_and_route",
                            {END: END, "classify_and_route": "classify_and_route"})
    g.add_conditional_edges("classify_and_route", lambda s: ROUTE_NODE[s["route"]],
                            {v: v for v in ROUTE_NODE.values()})
    for node in ROUTE_NODE.values():
        g.add_edge(node, "evidence_grader")
    g.add_conditional_edges("evidence_grader", after_grading,
                            {"answer_generator": "answer_generator", "adaptive_retry": "adaptive_retry"})
    g.add_conditional_edges("adaptive_retry", after_retry, {v: v for v in ROUTE_NODE.values()})
    g.add_edge("answer_generator", "self_rag_checker")
    g.add_conditional_edges("self_rag_checker", after_check,
                            {"finalize_and_log": "finalize_and_log", "adaptive_retry": "adaptive_retry"})
    g.add_edge("finalize_and_log", END)
    return g.compile()


# ====================================================================== evidence formatting
def _claim_line(rec: dict | None) -> str:
    if not rec:
        return "none"
    return (f"{rec['claim_id']} on {rec['policy_id']} ({rec['policy_type']}, policy {rec['policy_status']}, "
            f"{rec['start_date']} to {rec['end_date']}, deductible INR {rec['deductible']:,.0f}); incident "
            f"{rec['incident_type']} at {rec['location']} on {rec['incident_date']}; claimed INR "
            f"{rec['claimed_amount']:,.0f}; status {rec['status']}; notes: {rec['description']}")


def _valid_cites(state: ClaimState) -> set[str]:
    cites = {d.get("cite") for d in state.get("retrieved_docs", [])}
    cites |= {w.get("cite") for w in state.get("web_results", [])}
    if state.get("sql_result", {}).get("ok"):
        cites.add("S1")
    if state.get("claim_record"):
        cites.add("C1")
    return {c for c in cites if c}


def _question(state: "ClaimState") -> str:
    """The question the evidence should now be judged against: the rewritten query once an adaptive retry has
    happened (so a meta request like 'retrieved clause is irrelevant, try again' is graded as the real question),
    otherwise the literal user text."""
    if state.get("retry_count", 0) > 0 and state.get("active_query"):
        return state["active_query"]
    return state["user_query"]


def _evidence_block(state: ClaimState, limit: int = 6000) -> str:
    lines = []
    if state.get("claim_record"):
        lines.append(f"[C1] Claim record (SQLite): {_claim_line(state['claim_record'])}")
    for d in state.get("retrieved_docs", []):
        lines.append(f"[{d['cite']}] {d['source']} p.{d['page']} (relevance {d['score']:.2f}): {d['text']}")
    sql = state.get("sql_result") or {}
    if sql:
        if sql.get("ok"):
            rows = sql["rows"][:20]
            lines.append(f"[S1] SQL: {sql['sql']}\nColumns: {sql['columns']}\nRows ({len(sql['rows'])}): {rows}")
        else:
            lines.append(f"(SQL failed: {sql.get('error')})")
    for w in state.get("web_results", []):
        lines.append(f"[{w['cite']}] Web: {w['title']} - {w['url']} - {w['snippet']} (accessed {w['accessed']})")
    if state.get("web_error"):
        lines.append(f"(Web search: {state['web_error']})")
    text = "\n\n".join(lines) or "(no evidence collected)"
    return text[:limit]


def _offline_answer(state: ClaimState, insufficient: bool) -> str:
    """Template answer from evidence only (used when no LLM is reachable)."""
    out = []
    if insufficient:
        out.append("Evidence is insufficient to answer confidently after the allowed retries, "
                   "so the points below are partial and need checking.")
    rec = state.get("claim_record")
    if rec:
        active = rec["start_date"] <= rec["incident_date"] <= rec["end_date"] and rec["policy_status"] == "active"
        out.append(f"Claim {rec['claim_id']} is a {rec['incident_type'].replace('_', ' ')} claim of INR "
                   f"{rec['claimed_amount']:,.0f} at {rec['location']} on {rec['incident_date']}, under "
                   f"{rec['policy_id']} ({rec['policy_type']}), which was "
                   f"{'in force' if active else 'NOT in force'} on that date [C1].")
    for d in state.get("retrieved_docs", [])[:3]:
        snippet = re.sub(r"\s+", " ", d["text"])[:330]
        out.append(f"Relevant wording from {d['source']} p.{d['page']}: \"{snippet}...\" [{d['cite']}]")
    sql = state.get("sql_result") or {}
    if sql.get("ok"):
        if len(sql["rows"]) == 1 and len(sql["columns"]) <= 4:
            pairs = ", ".join(f"{c} = {v}" for c, v in zip(sql["columns"], sql["rows"][0]))
            out.append(f"The claims database returns: {pairs} [S1].")
        else:
            out.append(f"The claims database returned {len(sql['rows'])} row(s); see the SQL tab for the table [S1].")
    elif sql:
        out.append("The database query could not be completed safely, so no figures are given.")
    for w in state.get("web_results", [])[:3]:
        out.append(f"Public source: {w['title']} ({w['url']}) - indicative only, not proof [{w['cite']}].")
    if state.get("web_error") and state.get("route") in ("web_search", "hybrid"):
        out.append(f"External evidence could not be retrieved: {state['web_error']}")
    out.append("Human review: this is decision support only. A senior claims handler must confirm coverage, "
               "check any exclusions and missing evidence, and make the final decision.")
    return "\n\n".join(out)
