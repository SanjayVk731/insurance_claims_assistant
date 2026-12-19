"""(Re)create and seed data/claims.db. The app also does this automatically on first run.
Usage: python -m scripts.seed_db [--force]"""
import sys

from core import db

if __name__ == "__main__":
    path = db.init_db(force="--force" in sys.argv)
    for t in db.QUERYABLE_SCHEMA:
        print(t, db.run_select(f"SELECT COUNT(*) FROM {t}")["rows"][0][0])
    print("seeded", path)
