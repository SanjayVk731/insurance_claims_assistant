"""Synthetic, fully fictional data for the Insurance Claims Investigation Assistant.

Every name, city pairing, amount and identifier here is invented for teaching purposes.
The data is deterministic so the same seed always produces the same database.
"""
from __future__ import annotations

CUSTOMERS = [
    # customer_id, name, city, risk_segment
    ("CUS-001", "Ananya Rao", "Kolkata", "medium"),
    ("CUS-002", "Rahul Menon", "Mumbai", "low"),
    ("CUS-003", "Farah Siddiqui", "Chennai", "high"),
    ("CUS-004", "Vikram Iyer", "Bengaluru", "low"),
    ("CUS-005", "Meera Das", "Kolkata", "high"),
    ("CUS-006", "Arjun Kapoor", "Delhi", "medium"),
    ("CUS-007", "Lakshmi Narayan", "Chennai", "low"),
    ("CUS-008", "Sourav Ghosh", "Kolkata", "medium"),
]

POLICIES = [
    # policy_id, customer_id, policy_type, start_date, end_date, coverage_limit, deductible, status
    ("POL-201", "CUS-001", "property", "2026-01-01", "2026-12-31", 2500000, 10000, "active"),
    ("POL-202", "CUS-002", "motor", "2026-02-15", "2027-02-14", 800000, 5000, "active"),
    ("POL-203", "CUS-003", "property", "2025-07-01", "2026-06-30", 1800000, 15000, "expired"),
    ("POL-204", "CUS-004", "motor", "2026-04-01", "2027-03-31", 650000, 5000, "active"),
    ("POL-205", "CUS-005", "property", "2026-03-10", "2027-03-09", 3000000, 20000, "active"),
    ("POL-206", "CUS-006", "motor", "2026-01-20", "2027-01-19", 900000, 7500, "active"),
    ("POL-207", "CUS-007", "property", "2026-05-01", "2027-04-30", 2000000, 10000, "active"),
    ("POL-208", "CUS-008", "motor", "2026-06-01", "2027-05-31", 700000, 5000, "lapsed"),
]

# claim_id, policy_id, incident_date, incident_type, location, claimed_amount, approved_amount, status, description
CLAIMS = [
    ("CLM-1001", "POL-201", "2026-02-11", "water_damage", "Kolkata", 85000, 72000, "settled",
     "Burst kitchen pipe flooded the ground floor; plumber invoice and photos submitted."),
    ("CLM-1002", "POL-202", "2026-03-04", "collision", "Mumbai", 120000, 110000, "settled",
     "Rear-end collision at a signal; police report and garage estimate attached."),
    ("CLM-1003", "POL-204", "2026-04-22", "collision", "Bengaluru", 64000, 59000, "settled",
     "Side impact in a parking lot; third party admitted fault in writing."),
    ("CLM-1004", "POL-205", "2026-05-18", "fire", "Kolkata", 420000, 0, "rejected",
     "Kitchen fire; investigation found commercial cooking activity excluded under the policy."),
    ("CLM-1005", "POL-206", "2026-05-29", "theft", "Delhi", 380000, 340000, "settled",
     "Vehicle stolen from residential parking; FIR and both keys submitted."),
    ("CLM-1006", "POL-201", "2026-07-08", "flood", "Kolkata", 310000, 245000, "approved",
     "Monsoon flood water entered the premises; flood add-on active; surveyor visited."),
    ("CLM-1007", "POL-205", "2026-07-09", "flood", "Kolkata", 560000, 410000, "approved",
     "Flooding damaged furniture and electrical wiring during heavy rain."),
    ("CLM-1008", "POL-207", "2026-07-15", "storm", "Chennai", 140000, 120000, "settled",
     "Strong winds damaged roof sheets and a boundary wall."),
    ("CLM-1009", "POL-202", "2026-07-21", "flood", "Mumbai", 230000, 180000, "approved",
     "Car submerged in waterlogged street; engine hydrostatic lock reported."),
    ("CLM-1010", "POL-206", "2026-08-02", "collision", "Delhi", 95000, 88000, "settled",
     "Collision with a divider at night; no third party involved."),
    ("CLM-1011", "POL-208", "2026-08-11", "collision", "Kolkata", 150000, 0, "rejected",
     "Policy had lapsed for non-payment of premium before the incident date."),
    ("CLM-1012", "POL-201", "2026-08-19", "flood", "Kolkata", 95000, 0, "under_review",
     "Second flood claim within six weeks; surveyor report pending."),
    ("CLM-1013", "POL-204", "2026-08-25", "theft", "Bengaluru", 45000, 40000, "settled",
     "Alloy wheels and audio system stolen; FIR submitted."),
    ("CLM-1014", "POL-207", "2026-09-03", "water_damage", "Chennai", 70000, 52000, "approved",
     "Overhead tank overflow damaged ceiling plaster and paint."),
    ("CLM-1015", "POL-205", "2026-09-06", "flood", "Kolkata", 210000, 150000, "approved",
     "Basement storage flooded after drain overflow."),
    ("CLM-1016", "POL-202", "2026-09-14", "collision", "Mumbai", 60000, 55000, "settled",
     "Minor collision with an auto-rickshaw; both parties' statements recorded."),
    ("CLM-1017", "POL-206", "2026-09-27", "flood", "Delhi", 175000, 0, "under_review",
     "Vehicle parked in underpass during cloudburst; driver attempted to restart engine."),
    ("CLM-1018", "POL-203", "2026-10-05", "water_damage", "Chennai", 90000, 0, "rejected",
     "Incident occurred after policy expiry on 2026-06-30."),
    ("CLM-1019", "POL-204", "2026-10-12", "collision", "Bengaluru", 210000, 0, "under_review",
     "Head-on collision; driving licence validity being verified."),
    ("CLM-1020", "POL-207", "2026-10-30", "storm", "Chennai", 260000, 0, "under_review",
     "Cyclonic winds damaged solar panels and the roof structure."),
    ("CLM-1021", "POL-205", "2026-11-02", "theft", "Kolkata", 120000, 0, "open",
     "Burglary reported; police FIR filed, inventory list awaited."),
    ("CLM-1022", "POL-201", "2026-11-09", "fire", "Kolkata", 180000, 0, "open",
     "Short-circuit fire in the living room; fire brigade report requested."),
    ("CLM-1023", "POL-202", "2026-11-15", "theft", "Mumbai", 650000, 0, "open",
     "Car reported stolen; only one key submitted so far."),
    ("CLM-1024", "POL-206", "2026-11-20", "collision", "Delhi", 72000, 0, "open",
     "Low-speed collision in traffic; dashcam footage available."),
    ("CLM-1042", "POL-201", "2026-09-18", "water_damage", "Kolkata", 145000, 0, "under_review",
     "Water entered the ground floor after intense overnight rain; customer reports a burst "
     "rainwater down-pipe. Surveyor notes signs of older seepage on one wall. Plumber invoice "
     "submitted; photos of the down-pipe not yet received."),
]

# payment_id, claim_id, payment_date, amount, payment_status
PAYMENTS = [
    ("PAY-5001", "CLM-1001", "2026-03-02", 72000, "paid"),
    ("PAY-5002", "CLM-1002", "2026-03-28", 110000, "paid"),
    ("PAY-5003", "CLM-1003", "2026-05-10", 59000, "paid"),
    ("PAY-5004", "CLM-1005", "2026-06-30", 340000, "paid"),
    ("PAY-5005", "CLM-1006", "2026-08-01", 150000, "paid"),
    ("PAY-5006", "CLM-1006", "2026-08-20", 95000, "paid"),
    ("PAY-5007", "CLM-1007", "2026-08-05", 410000, "paid"),
    ("PAY-5008", "CLM-1008", "2026-08-09", 120000, "paid"),
    ("PAY-5009", "CLM-1009", "2026-08-16", 180000, "paid"),
    ("PAY-5010", "CLM-1010", "2026-08-24", 88000, "paid"),
    ("PAY-5011", "CLM-1013", "2026-09-12", 40000, "paid"),
    ("PAY-5012", "CLM-1014", "2026-09-25", 52000, "paid"),
    ("PAY-5013", "CLM-1015", "2026-10-01", 100000, "paid"),
    ("PAY-5014", "CLM-1015", "2026-10-15", 50000, "pending"),
    ("PAY-5015", "CLM-1016", "2026-10-02", 55000, "paid"),
    ("PAY-5016", "CLM-1006", "2026-09-01", 0, "reversed"),
    ("PAY-5017", "CLM-1009", "2026-09-02", 0, "reversed"),
    ("PAY-5018", "CLM-1007", "2026-08-30", 0, "on_hold"),
    ("PAY-5019", "CLM-1014", "2026-10-04", 0, "on_hold"),
    ("PAY-5020", "CLM-1015", "2026-11-01", 0, "on_hold"),
    ("PAY-5021", "CLM-1012", "2026-11-05", 0, "on_hold"),
    ("PAY-5022", "CLM-1042", "2026-10-10", 0, "on_hold"),
]

# Historical investigation logs (the app appends new ones at runtime).
# log_id, claim_id, query, selected_route, generated_sql, evidence_score, retry_count, timestamp
INVESTIGATION_LOGS = [
    (1, "CLM-1012", "Is the second flood claim on POL-201 covered?", "hybrid", "SELECT ...", 0.62, 1,
     "2026-11-06T10:15:00"),
    (2, "CLM-1017", "Does the policy cover engine damage after restart in water?", "document_rag", "", 0.81, 0,
     "2026-10-01T12:40:00"),
    (3, None, "Total approved flood claims in Kolkata", "sql",
     "SELECT SUM(approved_amount) FROM claims WHERE incident_type='flood' AND location='Kolkata'", 0.9, 0,
     "2026-10-20T09:05:00"),
]
