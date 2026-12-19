"""SQLite layer: schema, automatic seeding, read-only query execution and investigation logs."""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from . import seed_data

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "claims.db"
MAX_ROWS = 50

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL, risk_segment TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS policies (
    policy_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    policy_type TEXT NOT NULL, start_date TEXT NOT NULL, end_date TEXT NOT NULL,
    coverage_limit REAL NOT NULL, deductible REAL NOT NULL, status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY, policy_id TEXT NOT NULL REFERENCES policies(policy_id),
    incident_date TEXT NOT NULL, incident_type TEXT NOT NULL, location TEXT NOT NULL,
    claimed_amount REAL NOT NULL, approved_amount REAL NOT NULL, status TEXT NOT NULL, description TEXT
);
CREATE TABLE IF NOT EXISTS payments (
    payment_id TEXT PRIMARY KEY, claim_id TEXT NOT NULL REFERENCES claims(claim_id),
    payment_date TEXT NOT NULL, amount REAL NOT NULL, payment_status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS investigation_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT, claim_id TEXT, query TEXT NOT NULL,
    selected_route TEXT, generated_sql TEXT, evidence_score REAL, retry_count INTEGER,
    timestamp TEXT NOT NULL,
    final_answer TEXT, trace_json TEXT
);
"""

# Business tables the NL-to-SQL tool may read. investigation_logs is deliberately excluded.
QUERYABLE_SCHEMA: dict[str, list[str]] = {
    "customers": ["customer_id", "name", "city", "risk_segment"],
    "policies": ["policy_id", "customer_id", "policy_type", "start_date", "end_date",
                 "coverage_limit", "deductible", "status"],
    "claims": ["claim_id", "policy_id", "incident_date", "incident_type", "location",
               "claimed_amount", "approved_amount", "status", "description"],
    "payments": ["payment_id", "claim_id", "payment_date", "amount", "payment_status"],
}


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(path: Path | str = DB_PATH, force: bool = False) -> Path:
    """Create and seed the database if it is missing (runs automatically on first app start)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if force and path.exists():
        path.unlink()
    conn = connect(path)
    try:
        conn.executescript(SCHEMA_SQL)
        if conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 0:
            conn.executemany("INSERT INTO customers VALUES (?,?,?,?)", seed_data.CUSTOMERS)
            conn.executemany("INSERT INTO policies VALUES (?,?,?,?,?,?,?,?)", seed_data.POLICIES)
            conn.executemany("INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?)", seed_data.CLAIMS)
            conn.executemany("INSERT INTO payments VALUES (?,?,?,?,?)", seed_data.PAYMENTS)
            conn.executemany(
                "INSERT INTO investigation_logs (log_id, claim_id, query, selected_route, generated_sql, "
                "evidence_score, retry_count, timestamp) VALUES (?,?,?,?,?,?,?,?)",
                seed_data.INVESTIGATION_LOGS)
            conn.commit()
    finally:
        conn.close()
    return path


def schema_description() -> str:
    """Schema text used in the schema-aware NL-to-SQL prompt."""
    notes = {
        "claims": "incident_type in (water_damage, flood, fire, theft, collision, storm); "
                  "location is a city; status in (open, under_review, approved, settled, rejected); "
                  "dates are ISO text YYYY-MM-DD; amounts in INR",
        "policies": "policy_type in (motor, property); status in (active, expired, lapsed)",
        "payments": "payment_status in (paid, pending, on_hold, reversed)",
        "customers": "risk_segment in (low, medium, high)",
    }
    return "\n".join(f"{t}({', '.join(cols)})  -- {notes.get(t, '')}" for t, cols in QUERYABLE_SCHEMA.items())


# ------------------------------------------------------------------ SQL safety
FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|PRAGMA|CREATE|REPLACE|ATTACH|DETACH|VACUUM|REINDEX|TRUNCATE|GRANT|"
    r"TRIGGER|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|LOAD_EXTENSION)\b", re.I)
SQL_KEYWORDS = {
    "select", "from", "where", "and", "or", "not", "group", "by", "order", "asc", "desc", "limit", "as",
    "join", "inner", "left", "outer", "on", "sum", "count", "avg", "min", "max", "distinct", "having",
    "between", "in", "like", "is", "null", "case", "when", "then", "else", "end", "round", "lower", "upper",
    "date", "strftime", "coalesce", "with", "offset", "cast", "real", "integer", "text", "julianday",
    "substr", "abs", "total", "ifnull", "true", "false", "glob", "escape", "union", "all", "exists", "now",
    "current_date", "current_time", "current_timestamp", "datetime", "length", "nullif", "iif",
    "group_concat", "using", "cross", "natural", "except", "intersect", "over", "partition", "row_number",
    "rank", "filter", "collate", "nocase", "typeof", "instr", "trim", "ltrim", "rtrim",
}


class SQLValidationError(ValueError):
    pass


def validate_sql(sql: str) -> str:
    """Return a cleaned, single SELECT statement with a row limit, or raise SQLValidationError."""
    if not sql or not sql.strip():
        raise SQLValidationError("Empty SQL.")
    cleaned = sql.strip().strip("`").strip()
    cleaned = re.sub(r"^sql\s*", "", cleaned, flags=re.I).strip().rstrip(";").strip()
    if ";" in cleaned:
        raise SQLValidationError("Only one statement is allowed.")
    if "--" in cleaned or "/*" in cleaned:
        raise SQLValidationError("SQL comments are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.I):
        raise SQLValidationError("Only SELECT queries are allowed.")
    if FORBIDDEN.search(cleaned):
        raise SQLValidationError(f"Blocked keyword: {FORBIDDEN.search(cleaned).group(0).upper()}")
    if re.search(r"\binvestigation_logs\b|\bsqlite_\w+", cleaned, re.I):
        raise SQLValidationError("That table is not available to the query tool.")

    # Table names after FROM / JOIN must be known business tables (or CTE names).
    ctes = {m.lower() for m in re.findall(r"(\w+)\s+AS\s*\(", cleaned, re.I)}
    tables = {t.lower() for t in re.findall(r"\b(?:FROM|JOIN)\s+([A-Za-z_]\w*)", cleaned, re.I)}
    unknown_tables = tables - set(QUERYABLE_SCHEMA) - ctes
    if unknown_tables:
        raise SQLValidationError(f"Unknown table(s): {', '.join(sorted(unknown_tables))}")

    # Identifiers must be known columns, tables, aliases, keywords or functions.
    no_strings = re.sub(r"'(?:[^']|'')*'", "''", cleaned)
    aliases = {a.lower() for a in re.findall(r"\bAS\s+([A-Za-z_]\w*)", no_strings, re.I)}
    aliases |= {a.lower() for a in re.findall(
        r"\b(?:FROM|JOIN)\s+[A-Za-z_]\w*\s+(?:AS\s+)?([A-Za-z_]\w*)", no_strings, re.I)}
    known_cols = {c for cols in QUERYABLE_SCHEMA.values() for c in cols}
    allowed = known_cols | set(QUERYABLE_SCHEMA) | SQL_KEYWORDS | aliases | ctes
    identifiers = {i.lower() for i in re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", no_strings)}
    unknown = sorted(i for i in identifiers - allowed if not i.isdigit())
    if unknown:
        raise SQLValidationError(f"Unknown column or identifier(s): {', '.join(unknown[:5])}")

    if not re.search(r"\bLIMIT\s+\d+", cleaned, re.I):
        cleaned = f"{cleaned} LIMIT {MAX_ROWS}"
    return cleaned


def run_select(sql: str, path: Path | str = DB_PATH) -> dict[str, Any]:
    """Validate and execute a read-only query. Never raises; returns an error field instead."""
    try:
        safe_sql = validate_sql(sql)
    except SQLValidationError as exc:
        return {"sql": sql, "ok": False, "error": f"Blocked: {exc}", "columns": [], "rows": []}
    uri = f"file:{Path(path).as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
        try:
            cur = conn.execute(safe_sql)
            columns = [d[0] for d in cur.description or []]
            rows = [list(r) for r in cur.fetchmany(MAX_ROWS)]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return {"sql": safe_sql, "ok": False, "error": f"SQLite error: {exc}", "columns": [], "rows": []}
    return {"sql": safe_sql, "ok": True, "error": "", "columns": columns, "rows": rows}


# ------------------------------------------------------------------ lookups and logs
def get_claim(claim_id: str, path: Path | str = DB_PATH) -> dict[str, Any] | None:
    conn = connect(path)
    try:
        row = conn.execute(
            "SELECT c.*, p.policy_type, p.start_date, p.end_date, p.coverage_limit, p.deductible, "
            "p.status AS policy_status, cu.name AS customer_name, cu.city AS customer_city "
            "FROM claims c JOIN policies p ON p.policy_id = c.policy_id "
            "JOIN customers cu ON cu.customer_id = p.customer_id WHERE c.claim_id = ?",
            (claim_id.upper(),)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def log_investigation(state: dict[str, Any], path: Path | str = DB_PATH) -> int:
    conn = connect(path)
    try:
        cur = conn.execute(
            "INSERT INTO investigation_logs (claim_id, query, selected_route, generated_sql, evidence_score, "
            "retry_count, timestamp, final_answer, trace_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (state.get("claim_id") or None, state.get("user_query", ""), state.get("route", ""),
             state.get("sql_query", ""), float(state.get("evidence_score") or 0.0),
             int(state.get("retry_count") or 0), datetime.now().isoformat(timespec="seconds"),
             state.get("final_answer", ""), json.dumps(state.get("trace", []), default=str)))
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def recent_investigations(limit: int = 25, path: Path | str = DB_PATH) -> list[dict[str, Any]]:
    conn = connect(path)
    try:
        rows = conn.execute(
            "SELECT log_id, timestamp, claim_id, query, selected_route, evidence_score, retry_count, "
            "generated_sql FROM investigation_logs ORDER BY log_id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
