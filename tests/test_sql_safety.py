"""NL-to-SQL safety: only validated, read-only SELECTs on known tables/columns reach SQLite."""
import pytest

from core import db


@pytest.fixture(autouse=True, scope="module")
def seeded():
    db.init_db()


@pytest.mark.parametrize("sql", [
    "DELETE FROM claims", "DROP TABLE claims", "UPDATE claims SET status='approved'",
    "INSERT INTO claims VALUES (1)", "ALTER TABLE claims ADD x", "PRAGMA table_info(claims)",
    "SELECT * FROM claims; DROP TABLE claims", "SELECT * FROM investigation_logs",
    "SELECT * FROM sqlite_master", "SELECT password FROM claims", "SELECT * FROM users",
    "SELECT * FROM claims -- comment",
])
def test_blocked(sql):
    res = db.run_select(sql)
    assert not res["ok"] and res["error"].startswith("Blocked")


def test_valid_select_gets_limit_and_runs():
    res = db.run_select("SELECT location, SUM(approved_amount) AS total FROM claims GROUP BY location")
    assert res["ok"] and "LIMIT 50" in res["sql"] and len(res["rows"]) == 5


def test_alias_join_allowed():
    res = db.run_select("SELECT c.claim_id, p.policy_type FROM claims c JOIN policies p ON p.policy_id = c.policy_id "
                        "WHERE c.claim_id = 'CLM-1042'")
    assert res["ok"] and res["rows"] == [["CLM-1042", "property"]]


def test_empty_result_is_not_an_error():
    res = db.run_select("SELECT * FROM claims WHERE location = 'Atlantis'")
    assert res["ok"] and res["rows"] == []


def test_read_only_connection():
    before = db.run_select("SELECT COUNT(*) FROM claims")["rows"][0][0]
    db.run_select("DELETE FROM claims")
    assert db.run_select("SELECT COUNT(*) FROM claims")["rows"][0][0] == before


def test_seed_minimums():
    counts = {t: db.run_select(f"SELECT COUNT(*) FROM {t}")["rows"][0][0] for t in db.QUERYABLE_SCHEMA}
    assert counts["claims"] >= 20 and counts["customers"] >= 5 and counts["policies"] >= 4
    assert counts["payments"] >= 20
