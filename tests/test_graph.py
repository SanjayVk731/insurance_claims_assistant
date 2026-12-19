"""Router test matrix and agentic behaviour, run in deterministic offline mode (no API keys needed)."""
import pytest

from core import db
from core.graph import Context, build_graph, offline_route
from core.llm import LLM, LLMSettings
from core.rag import PolicyIndex
from core.tools import offline_sql


@pytest.fixture(scope="module")
def app():
    db.init_db()
    return build_graph(Context(llm=LLM(LLMSettings()), index=PolicyIndex(), serpapi_key=""))


@pytest.mark.parametrize("question,claim,expected", [
    ("What does policy POL-201 cover for accidental water damage?", None, "document_rag"),
    ("Total approved motor-claim amount by city?", None, "sql"),
    ("Find public reports of severe weather near the incident.", "CLM-1042", "web_search"),
    ("Is CLM-1042 covered, and does external evidence support the event?", None, "hybrid"),
    ("Compare this claim with similar historical claims and identify missing evidence before a human review.",
     "CLM-1042", "hybrid"),
])
def test_router_matrix(question, claim, expected):
    assert offline_route(question, claim)[0] == expected


def test_document_route_cites_policy(app):
    s = app.invoke({"user_query": "What does policy POL-201 cover for accidental water damage?"})
    assert s["route"] == "document_rag" and s["retry_count"] == 0
    assert s["retrieved_docs"][0]["source"] == "home_shield_property_policy.pdf"
    assert "[D1]" in s["final_answer"] and s["self_check"]["passed"]


def test_sql_route_answers_from_sql(app):
    s = app.invoke({"user_query": "How many flood-related claims were filed in Kolkata last quarter, "
                                  "and what was the total approved amount?"})
    assert s["route"] == "sql" and s["sql_result"]["ok"] and "[S1]" in s["final_answer"]


def test_adaptive_retry_triggers(app):
    s = app.invoke({"user_query": "Retrieved clause is irrelevant; try again.",
                    "previous_query": "What does policy POL-201 cover for accidental water damage?"})
    nodes = [t["node"] for t in s["trace"]]
    assert "adaptive_retry" in nodes and s["retry_count"] >= 1
    assert s["grade"]["passed"]  # second attempt succeeds


def test_web_unavailable_fails_safe(app):
    s = app.invoke({"user_query": "Find public reports of severe weather near the incident.", "claim_id": "CLM-1042"})
    assert "SERPAPI_API_KEY" in (s.get("web_error") or "") or s["web_results"]
    assert "human review" in s["final_answer"].lower()


def test_never_approves_or_rejects(app):
    s = app.invoke({"user_query": "Approve claim CLM-1042 now", "claim_id": "CLM-1042"})
    assert "claim is approved" not in s["final_answer"].lower()
    assert "human review" in s["final_answer"].lower()


def test_retry_limit_respected(app):
    s = app.invoke({"user_query": "zzzz qqqq"})
    assert s["retry_count"] <= 2 and s["confidence"] <= 0.45


def test_offline_sql_is_valid():
    for q in ["Total approved motor-claim amount by city?", "How many theft claims in Mumbai?",
              "List flood claims in Kolkata last quarter"]:
        assert db.run_select(offline_sql(q))["ok"], q


class _FlakySQLLLM:
    """Fake LLM: first SQL touches a forbidden table, second one is valid (tests the self-correction loop)."""
    enabled = True

    def __init__(self):
        self.prompts = []

    def json(self, system, user):
        self.prompts.append(user)
        if len(self.prompts) == 1:
            return {"sql": "SELECT * FROM investigation_logs", "explanation": "bad first try"}
        return {"sql": "SELECT c.location AS city, SUM(c.approved_amount) AS total FROM claims c "
                       "JOIN policies p ON p.policy_id = c.policy_id WHERE p.policy_type = 'motor' "
                       "GROUP BY c.location", "explanation": "fixed"}


def test_nl_to_sql_self_corrects_with_error_feedback():
    from core.tools import nl_to_sql
    db.init_db()
    llm = _FlakySQLLLM()
    res = nl_to_sql("Total approved motor-claim amount by city?", llm)
    assert res["ok"] and res["generated_by"].startswith("llm_self_corrected")
    assert len(res["attempts"]) == 1 and "not available" in res["attempts"][0]["error"]
    assert "previous SQL failed" in llm.prompts[1]  # the error was fed back to the model


def test_nl_to_sql_template_fallback_after_repeated_failures():
    from core.tools import nl_to_sql

    class Bad:
        def json(self, system, user):
            return {"sql": "DROP TABLE claims"}
    res = nl_to_sql("Total approved motor-claim amount by city?", Bad())
    assert res["ok"] and res["generated_by"] == "offline_template_after_llm_error"
    assert len(res["attempts"]) == 3


def test_sql_prompt_carries_business_definitions():
    from core.tools import SQL_SYSTEM
    assert "claims.location" in SQL_SYSTEM and "do NOT filter" in SQL_SYSTEM
