"""Tools used by the LangGraph nodes: safe NL-to-SQL and SerpAPI web search (LangChain tools)."""
from __future__ import annotations

import re
from datetime import date
from typing import Any

import requests

from . import db
from .llm import LLM, LLMUnavailable

try:
    from langchain_core.tools import tool
except Exception:  # pragma: no cover
    def tool(*args, **kwargs):  # type: ignore
        def wrap(fn):
            fn.invoke = lambda inp: fn(**inp) if isinstance(inp, dict) else fn(inp)
            fn.name = fn.__name__
            return fn
        return wrap(args[0]) if args and callable(args[0]) else wrap

CITIES = ["Kolkata", "Mumbai", "Chennai", "Bengaluru", "Delhi"]
INCIDENTS = {"flood": "flood", "water": "water_damage", "fire": "fire", "theft": "theft", "stolen": "theft",
             "collision": "collision", "accident": "collision", "storm": "storm", "cyclone": "storm"}

# ------------------------------------------------------------------ NL-to-SQL
SQL_SYSTEM = """You translate an insurance analyst's question into ONE read-only SQLite query.

Rules:
- Use ONLY these tables and columns:
{schema}
- Output a single SELECT (or WITH ... SELECT). Never INSERT, UPDATE, DELETE, DROP, ALTER, CREATE or PRAGMA.
- Join claims -> policies on policy_id, policies -> customers on customer_id, payments -> claims on claim_id.
- "Motor claims" means policies.policy_type = 'motor'; "property claims" means policy_type = 'property'.
- Dates are ISO text 'YYYY-MM-DD'. Today is {today}. "Last quarter" means the previous full calendar quarter.
- City names are stored capitalised, e.g. 'Kolkata'. Use LIMIT 50 for row-level results.
- If a claim_id is given, filter on it where relevant.
- Business definitions: "approved amount" = SUM(claims.approved_amount) over ALL matching claims; do NOT filter on
  claims.status unless the question names a status. "City" means claims.location (where the incident happened);
  use customers.city only if the question is about the customer's home city.
- Use the aliases c (claims), p (policies), cu (customers), pay (payments) and give every aggregate a readable
  alias, e.g. SUM(c.approved_amount) AS total_approved. Group by every non-aggregated column.
Return JSON: {{"sql": "...", "explanation": "one sentence"}}"""


def last_quarter(today: date | None = None) -> tuple[str, str]:
    today = today or date.today()
    q = (today.month - 1) // 3  # current quarter index 0..3
    year, prev = (today.year, q - 1) if q > 0 else (today.year - 1, 3)
    start_month = prev * 3 + 1
    end = {1: "03-31", 4: "06-30", 7: "09-30", 10: "12-31"}[start_month]
    return f"{year}-{start_month:02d}-01", f"{year}-{end}"


def offline_sql(question: str, claim_id: str | None = None) -> str:
    """Deterministic template SQL used when no LLM is available (covers the common analytics asks)."""
    q = question.lower()
    city = next((c for c in CITIES if c.lower() in q), None)
    incident = next((v for k, v in INCIDENTS.items() if k in q), None)
    where = []
    if incident:
        where.append(f"c.incident_type = '{incident}'")
    if city:
        where.append(f"c.location = '{city}'")
    if "motor" in q or "vehicle" in q or "car" in q:
        where.append("p.policy_type = 'motor'")
    elif "property" in q or "home" in q:
        where.append("p.policy_type = 'property'")
    if "last quarter" in q:
        start, end = last_quarter()
        where.append(f"c.incident_date BETWEEN '{start}' AND '{end}'")
    cid = claim_id or (re.search(r"CLM-\d{4}", question, re.I).group(0).upper()
                       if re.search(r"CLM-\d{4}", question, re.I) else None)
    base = "FROM claims c JOIN policies p ON p.policy_id = c.policy_id"
    w = (" WHERE " + " AND ".join(where)) if where else ""
    if "payment" in q and cid:
        return f"SELECT payment_id, payment_date, amount, payment_status FROM payments WHERE claim_id = '{cid}'"
    if ("similar" in q or "compare" in q) and cid:
        return ("SELECT c2.claim_id, c2.incident_type, c2.location, c2.claimed_amount, c2.approved_amount, "
                "c2.status FROM claims c1 JOIN claims c2 ON c2.incident_type = c1.incident_type "
                f"AND c2.location = c1.location AND c2.claim_id <> c1.claim_id WHERE c1.claim_id = '{cid}'")
    if cid and not where:
        return ("SELECT c.claim_id, c.policy_id, p.policy_type, p.status AS policy_status, p.start_date, "
                "p.end_date, c.incident_date, c.incident_type, c.location, c.claimed_amount, "
                f"c.approved_amount, c.status {base} WHERE c.claim_id = '{cid}'")
    if " by city" in q or "per city" in q or "each city" in q:
        return (f"SELECT c.location AS city, COUNT(*) AS claims, SUM(c.approved_amount) AS total_approved "
                f"{base}{w} GROUP BY c.location ORDER BY total_approved DESC")
    if "how many" in q or "count" in q or "total" in q or "sum" in q:
        return f"SELECT COUNT(*) AS claim_count, SUM(c.approved_amount) AS total_approved {base}{w}"
    return (f"SELECT c.claim_id, c.incident_date, c.incident_type, c.location, c.claimed_amount, "
            f"c.approved_amount, c.status {base}{w} ORDER BY c.incident_date DESC")


MAX_SQL_ATTEMPTS = 3  # LLM generation + up to two error-guided self-corrections, then the safe template


def _extract_sql(out: dict[str, Any]) -> tuple[str, str]:
    """Models sometimes use another key name; accept the common ones."""
    lowered = {str(k).lower(): v for k, v in out.items()}
    sql = next((lowered[k] for k in ("sql", "query", "sql_query") if lowered.get(k)), "")
    return str(sql), str(lowered.get("explanation", ""))


def nl_to_sql(question: str, llm: LLM, claim_id: str | None = None,
              previous_error: str = "") -> dict[str, Any]:
    """Generate SQL (LLM, schema-aware) -> validate -> execute read-only.

    If the generated SQL is blocked by the validator or fails in SQLite, the error is fed back to the LLM for a
    corrected query (self-correction loop). Only if every attempt fails does the deterministic template run.
    Every attempt, with its SQL and error, is kept in ``attempts`` so the UI and trace can show it.
    """
    attempts: list[dict[str, Any]] = []
    explanation = ""
    error_for_prompt = previous_error
    system = SQL_SYSTEM.format(schema=db.schema_description(), today=date.today().isoformat())
    for n in range(1, MAX_SQL_ATTEMPTS + 1):
        try:
            user = f"Question: {question}\nClaim ID filter: {claim_id or 'none'}"
            if error_for_prompt:
                user += f"\nThe previous SQL failed with: {error_for_prompt}. Write a corrected query."
            out = llm.json(system, user)
            sql, explanation = _extract_sql(out)
        except LLMUnavailable as exc:
            if not attempts:  # no LLM at all: plain offline template
                result = db.run_select(offline_sql(question, claim_id))
                result.update(generated_by="offline_template", explanation=str(exc), attempts=[])
                return result
            attempts.append({"attempt": n, "sql": "", "error": f"LLM unavailable: {exc}"})
            break
        result = db.run_select(sql)
        if result["ok"]:
            result.update(generated_by="llm" if n == 1 else f"llm_self_corrected (attempt {n})",
                          explanation=explanation, attempts=attempts)
            return result
        attempts.append({"attempt": n, "sql": sql, "error": result["error"]})
        error_for_prompt = result["error"]
    fallback = db.run_select(offline_sql(question, claim_id))
    fallback.update(generated_by="offline_template_after_llm_error", explanation=explanation,
                    first_error=attempts[0]["error"] if attempts else "", attempts=attempts)
    return fallback


# ------------------------------------------------------------------ SerpAPI web search
class WebSearchUnavailable(Exception):
    pass


def serpapi_search(query: str, api_key: str, num: int = 5) -> list[dict[str, Any]]:
    if not api_key:
        raise WebSearchUnavailable("SERPAPI_API_KEY is not configured, so web search is unavailable.")
    try:
        resp = requests.get("https://serpapi.com/search.json",
                            params={"engine": "google", "q": query, "num": num, "api_key": api_key,
                                    "gl": "in", "hl": "en"}, timeout=25)
    except requests.RequestException as exc:
        raise WebSearchUnavailable(f"SerpAPI could not be reached: {exc.__class__.__name__}") from exc
    if resp.status_code == 429:
        raise WebSearchUnavailable("SerpAPI rate limit reached (HTTP 429). Try again later.")
    if resp.status_code >= 400:
        raise WebSearchUnavailable(f"SerpAPI returned HTTP {resp.status_code}.")
    data = resp.json()
    if data.get("error"):
        raise WebSearchUnavailable(f"SerpAPI: {data['error']}")
    accessed = date.today().isoformat()
    results = []
    for r in data.get("organic_results", [])[:num]:
        results.append({"title": r.get("title", ""), "url": r.get("link", ""),
                        "snippet": r.get("snippet", ""), "date": r.get("date", ""), "accessed": accessed})
    return results


def make_web_tool(api_key: str):
    @tool("insurance_web_search")
    def insurance_web_search(query: str) -> list[dict]:
        """Search the public web (SerpAPI/Google) for current external facts such as weather events,
        regulations or news. Returns title, url, snippet and access date for each result."""
        return serpapi_search(query, api_key)
    return insurance_web_search
