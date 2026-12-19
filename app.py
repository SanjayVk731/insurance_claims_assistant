"""Streamlit UI - Agentic Insurance Claims Investigation Assistant.

Run locally:  streamlit run app.py
Secrets (Streamlit Cloud > App settings > Secrets, or .streamlit/secrets.toml):
    GEMINI_API_KEY (or OPENAI_API_KEY / OPENROUTER_API_KEY / GROQ_API_KEY), SERPAPI_API_KEY
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from core import db
from core.graph import MAX_RETRIES, ROUTE_NODE, Context, build_graph
from core.llm import LLM, settings_from_secrets
from core.rag import PolicyIndex

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Claims Investigation Assistant", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------- setup (auto-seeds SQLite on first run)
db.init_db()


def read_secrets() -> dict:
    try:
        return {k: st.secrets[k] for k in st.secrets}
    except Exception:  # no secrets file locally
        return {}


@st.cache_resource(show_spinner="Indexing policy documents...")
def policy_index(extra_key: str = "", extra: tuple = ()) -> PolicyIndex:
    return PolicyIndex(extra_files=list(extra))


secrets = read_secrets()
with st.sidebar:
    st.header("⚙️ Configuration")
    pasted = st.text_input("Optional: paste a Gemini API key for this session", type="password",
                           help="Used only in this browser session. Permanent keys belong in Streamlit Secrets.")
    if pasted.strip():
        secrets = {**secrets, "GEMINI_API_KEY": pasted.strip().split("=")[-1].strip().strip('"')}
    settings = settings_from_secrets(secrets)
    serp_key = str(secrets.get("SERPAPI_API_KEY", "")).strip()
    st.markdown(f"**LLM:** {'🟢 ' + settings.label if settings.enabled else '🟠 offline fallback (no key)'}")
    st.markdown(f"**Web search (SerpAPI):** {'🟢 configured' if serp_key else '🟠 not configured'}")
    st.caption(f"Max adaptive retries: {MAX_RETRIES}")
    st.divider()
    st.subheader("Router test matrix")
    EXAMPLES = [
        ("Document RAG", "What does policy POL-201 cover for accidental water damage?", ""),
        ("NL-to-SQL", "Total approved motor-claim amount by city?", ""),
        ("Web Search", "Find public reports of severe weather near the incident.", "CLM-1042"),
        ("Hybrid", "Is CLM-1042 covered, and does external evidence support the event?", "CLM-1042"),
        ("Adaptive Retry", "Retrieved clause is irrelevant; try again.", ""),
        ("SQL (brief example)", "How many flood-related claims were filed in Kolkata last quarter, and what "
                                "was the total approved amount?", ""),
        ("Hybrid (similar claims)", "Compare this claim with similar historical claims and identify missing "
                                    "evidence before a human review.", "CLM-1042"),
    ]
    for label, q, cid in EXAMPLES:
        if st.button(f"{label}", width="stretch", help=q):
            st.session_state["q"], st.session_state["cid"] = q, cid
            if label == "Adaptive Retry" and not st.session_state.get("previous_query"):
                st.session_state["previous_query"] = EXAMPLES[0][1]
    st.divider()
    with st.expander("Architecture diagram"):
        img = ROOT / "docs" / "architecture.png"
        if img.exists():
            st.image(str(img))
    st.caption("Decision support only. This tool never approves or rejects a claim.")

st.title("🛡️ Agentic Insurance Claims Investigation Assistant")
st.caption("LangGraph router → Document RAG / NL-to-SQL / Web Search / Hybrid → Evidence grader → "
           "Adaptive retry → Self-RAG check. All data is synthetic.")
if settings.enabled is False:
    st.info("Running in **offline mode**: routing, SQL and answers use deterministic rules and templates. "
            "Add `GEMINI_API_KEY` in Streamlit Secrets (or paste one in the sidebar) for full LLM reasoning.")

tab_ask, tab_trace, tab_data = st.tabs(["🔎 Ask & Investigate", "🧭 Trace & History", "🗄️ Data"])

STAGES = [
    ("1. Query received", ["receive_query"]),
    ("2. Routing", ["classify_and_route"]),
    ("3. Tool execution", list(ROUTE_NODE.values()) + ["adaptive_retry"]),
    ("4. Evidence grading", ["evidence_grader"]),
    ("5. Self-RAG check", ["answer_generator", "self_rag_checker"]),
    ("6. Final answer", ["finalize_and_log"]),
]
ICON = {"pending": "⚪ Pending", "running": "🔵 Running", "completed": "🟢 Completed", "passed": "🟢 Passed",
        "retry": "🟠 Retry", "failed": "🔴 Failed"}
TOOL_NAME = {"document_retriever": "Document RAG (FAISS)", "nl_to_sql": "NL-to-SQL (SQLite)",
             "web_search": "Web search (SerpAPI)", "hybrid_retriever": "Hybrid (RAG + SQL + Web)",
             "adaptive_retry": "Adaptive retry (rewrite / re-route)"}


NEXT_STAGE = {"receive_query": STAGES[1][0], "classify_and_route": STAGES[2][0],
              **{n: STAGES[3][0] for n in ROUTE_NODE.values()},
              "answer_generator": STAGES[4][0], "self_rag_checker": STAGES[5][0]}


def stage_table(status: dict[str, tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame([{"Stage": s, "Status": ICON[status.get(s, ("pending", ""))[0]],
                          "What the user sees": status.get(s, ("pending", "Waiting"))[1]} for s, _ in STAGES])


def stage_of(node: str) -> str:
    return next(s for s, nodes in STAGES if node in nodes)


# ---------------------------------------------------------------- Ask & Investigate
with tab_ask:
    c1, c2 = st.columns([3, 1])
    question = c1.text_area("Question", key="q", height=90,
                            placeholder="e.g. Is claim CLM-1042 covered under the customer's policy?")
    claim_id = c2.text_input("Claim ID (optional)", key="cid", placeholder="CLM-1042")
    upload = c2.file_uploader("Claim document (optional PDF)", type=["pdf"])
    run = st.button("▶ Run Investigation", type="primary")

    if run and question.strip():
        extra = ()
        extra_key = ""
        if upload is not None:
            data = upload.getvalue()
            extra_key = hashlib.sha1(data).hexdigest()
            extra = ((upload.name, data),)
        try:
            index = policy_index(extra_key, extra)
        except Exception as exc:
            st.error(f"Could not read the documents: {exc}")
            st.stop()
        llm = LLM(settings)
        graph = build_graph(Context(llm=llm, index=index, serpapi_key=serp_key))

        st.subheader("Live flow")
        m1, m2, m3, m4 = st.columns(4)
        node_box, route_box, retry_box, tool_box = m1.empty(), m2.empty(), m3.empty(), m4.empty()
        table_box = st.empty()
        status: dict[str, tuple[str, str]] = {STAGES[0][0]: ("running", "Validating input")}
        table_box.dataframe(stage_table(status), hide_index=True, width="stretch")
        state: dict = {"user_query": question.strip(), "claim_id": claim_id.strip() or None,
                       "previous_query": st.session_state.get("previous_query", "")}
        with st.status("Running LangGraph workflow...", expanded=True) as live:
            try:
                for update in graph.stream(state, stream_mode="updates", config={"recursion_limit": 40}):
                    for node, delta in update.items():
                        state.update(delta or {})
                        last = (state.get("trace") or [{}])[-1]
                        stage = stage_of(node)
                        st_code = last.get("status", "completed")
                        if node == "adaptive_retry":
                            st_code = "retry"
                        if node == "answer_generator":
                            st_code = "running"
                        status[stage] = (st_code, last.get("detail", "")[:140])
                        nxt = NEXT_STAGE.get(node)
                        if node == "evidence_grader":
                            nxt = STAGES[2][0] if st_code == "retry" else STAGES[4][0]
                        if nxt and status.get(nxt, ("pending",))[0] in ("pending", "completed", "passed", "retry"):
                            status[nxt] = ("running", "Working...")
                        node_box.metric("Current node", node)
                        route_box.metric("Selected route", state.get("route", "-"))
                        retry_box.metric("Retries", f"{state.get('retry_count', 0)} / {MAX_RETRIES}")
                        if node in TOOL_NAME:
                            tool_box.metric("Tool in use", TOOL_NAME[node])
                        table_box.dataframe(stage_table(status), hide_index=True, width="stretch")
                        live.write(f"**{node}** → {last.get('status', '')}: {last.get('detail', '')}")
                live.update(label="Investigation complete", state="complete", expanded=False)
            except Exception as exc:  # friendly failure, never a stack trace for the analyst
                live.update(label="Investigation stopped", state="error")
                st.error(f"The workflow stopped: {exc.__class__.__name__}: {str(exc)[:300]}")
                st.stop()

        if state.get("error"):
            st.warning(state["error"])
            st.stop()
        st.session_state["previous_query"] = state.get("user_query", "")
        st.session_state["last_state"] = state

    state = st.session_state.get("last_state")
    if state:
        st.subheader("Answer")
        conf = state.get("confidence", 0)
        a1, a2, a3 = st.columns(3)
        a1.metric("Confidence", f"{conf:.2f} ({state.get('confidence_label', '-')})")
        a2.metric("Route path", " → ".join(state.get("route_history", [])))
        a3.metric("Evidence grade", f"{state.get('evidence_score', 0):.2f}")
        st.warning("⚠️ Human review required: decision support only. This assistant does not approve or "
                   "reject claims.")
        st.markdown(state.get("final_answer", ""))
        for note in state.get("llm_notes", []):
            st.caption(f"ℹ️ {note}")

        st.subheader("Evidence")
        t_doc, t_sql, t_web, t_claim = st.tabs(["📄 Policy chunks", "🧮 SQL", "🌐 Web sources", "📁 Claim record"])
        with t_doc:
            docs = state.get("retrieved_docs", [])
            if not docs:
                st.caption("No document retrieval on this route.")
            for d in docs:
                with st.expander(f"[{d['cite']}] {d['source']} - page {d['page']} - relevance {d['score']:.2f}"):
                    st.write(d["text"])
        with t_sql:
            sql = state.get("sql_result") or {}
            if not sql:
                st.caption("No SQL on this route.")
            else:
                st.code(sql.get("sql", ""), language="sql")
                st.caption(f"Generated by: {sql.get('generated_by', '-')}  ·  read-only, SELECT-only, max 50 rows")
                for att in sql.get("attempts", []):
                    st.warning(f"SQL attempt {att['attempt']} was rejected and sent back to the model for correction: "
                               f"{att['error']}")
                    if att.get("sql"):
                        st.code(att["sql"], language="sql")
                if sql.get("ok"):
                    st.dataframe(pd.DataFrame(sql["rows"], columns=sql["columns"]), hide_index=True)
                    if not sql["rows"]:
                        st.info("The query ran but returned no rows.")
                else:
                    st.error(sql.get("error"))
        with t_web:
            web = state.get("web_results", [])
            if state.get("web_error"):
                st.info(state["web_error"])
            q = next((t.get("query") for t in state.get("trace", []) if t["node"] in ("web_search", "hybrid_retriever")
                      and t.get("query")), "")
            if q:
                st.caption(f"Search query: {q}")
            for w in web:
                st.markdown(f"**[{w['cite']}] [{w['title']}]({w['url']})**  \n{w['snippet']}  \n"
                            f"_Accessed {w['accessed']}. Snippets are indicative, not proof._")
        with t_claim:
            if state.get("claim_record"):
                st.json(state["claim_record"])
            else:
                st.caption("No claim ID supplied.")
        st.download_button("⬇️ Download investigation trace (JSON)",
                           json.dumps({k: v for k, v in state.items() if k != "claim_record"} |
                                      {"claim_record": state.get("claim_record")}, indent=2, default=str),
                           file_name=f"investigation_{state.get('log_id', 'run')}.json", mime="application/json")

# ---------------------------------------------------------------- Trace & History
with tab_trace:
    state = st.session_state.get("last_state")
    if state:
        st.subheader("Route trace (latest run)")
        st.dataframe(pd.DataFrame([{"#": i + 1, "node": t["node"], "status": t["status"], "route": t["route"],
                                    "retry": t["retry_count"], "detail": t["detail"]}
                                   for i, t in enumerate(state.get("trace", []))]),
                     hide_index=True, width="stretch")
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Evidence grade**")
            st.json(state.get("grade", {}))
        with g2:
            st.markdown("**Self-RAG check**")
            st.json(state.get("self_check", {}))
        if state.get("rewrites"):
            st.markdown("**Adaptive rewrites:** " + " → ".join(f"`{r}`" for r in state["rewrites"]))
    st.subheader("Previous investigations (SQLite investigation_logs)")
    st.dataframe(pd.DataFrame(db.recent_investigations()), hide_index=True, width="stretch")

# ---------------------------------------------------------------- Data browser
with tab_data:
    st.caption("Synthetic tables used by the NL-to-SQL tool.")
    conn = db.connect()
    for table in db.QUERYABLE_SCHEMA:
        with st.expander(table):
            st.dataframe(pd.read_sql_query(f"SELECT * FROM {table}", conn), hide_index=True)
    conn.close()
    st.caption("Policy documents: " + ", ".join(p.name for p in sorted((ROOT / "data" / "policies").glob("*.pdf"))))
