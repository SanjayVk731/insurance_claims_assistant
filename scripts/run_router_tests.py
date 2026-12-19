"""Run the mandatory router test matrix end-to-end and save traces to sample_output/.
Usage: python -m scripts.run_router_tests     (uses Streamlit-style secrets from .streamlit/secrets.toml if present)"""
import json
import tomllib
from pathlib import Path

from core import db
from core.graph import Context, build_graph
from core.llm import LLM, settings_from_secrets
from core.rag import PolicyIndex

ROOT = Path(__file__).resolve().parent.parent
MATRIX = [
    ("Document RAG", "What does policy POL-201 cover for accidental water damage?", None, ""),
    ("NL-to-SQL", "Total approved motor-claim amount by city?", None, ""),
    ("Web Search", "Find public reports of severe weather near the incident.", "CLM-1042", ""),
    ("Hybrid", "Is CLM-1042 covered, and does external evidence support the event?", None, ""),
    ("Adaptive Retry", "Retrieved clause is irrelevant; try again.", None,
     "What does policy POL-201 cover for accidental water damage?"),
]

if __name__ == "__main__":
    secrets_file = ROOT / ".streamlit" / "secrets.toml"
    secrets = tomllib.loads(secrets_file.read_text()) if secrets_file.exists() else {}
    settings = settings_from_secrets(secrets)
    db.init_db()
    app = build_graph(Context(llm=LLM(settings), index=PolicyIndex(),
                              serpapi_key=str(secrets.get("SERPAPI_API_KEY", ""))))
    out_dir = ROOT / "sample_output"
    out_dir.mkdir(exist_ok=True)
    summary = []
    for label, q, cid, prev in MATRIX:
        s = app.invoke({"user_query": q, "claim_id": cid, "previous_query": prev}, config={"recursion_limit": 40})
        summary.append({"test": label, "question": q, "route_path": s.get("route_history"),
                        "retries": s.get("retry_count"), "evidence_score": s.get("evidence_score"),
                        "self_rag_passed": s.get("self_check", {}).get("passed"), "confidence": s.get("confidence")})
        print(f"{label:15s} -> {' -> '.join(s.get('route_history', []))} | retries {s.get('retry_count')} | "
              f"grade {s.get('evidence_score'):.2f} | self-RAG {s.get('self_check', {}).get('passed')}")
        if label in ("Hybrid", "Adaptive Retry"):
            fname = out_dir / f"sample_trace_{label.lower().replace(' ', '_')}.json"
            fname.write_text(json.dumps({"mode": settings.label, **s}, indent=2, default=str))
    (out_dir / "router_matrix_results.json").write_text(json.dumps({"mode": settings.label, "results": summary},
                                                                     indent=2))
