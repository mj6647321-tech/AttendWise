import json
import sqlite3
from contextlib import closing
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "storage/attendwise.db"


def connect_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_database():
    with closing(connect_db()) as conn, conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS appointments (
                appointment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                status TEXT DEFAULT 'BOOKED',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS noshow_feature_snapshot (
                snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                appointment_id INTEGER NOT NULL,
                features TEXT NOT NULL,
                FOREIGN KEY (appointment_id) REFERENCES appointments(appointment_id)
            );
            CREATE TABLE IF NOT EXISTS noshow_risk_score (
                score_id INTEGER PRIMARY KEY AUTOINCREMENT,
                appointment_id INTEGER NOT NULL,
                probability REAL, risk_level TEXT, confidence TEXT,
                source TEXT, model_version TEXT, human_review INTEGER,
                recommendation TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (appointment_id) REFERENCES appointments(appointment_id)
            );
            CREATE TABLE IF NOT EXISTS noshow_inference_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                appointment_id INTEGER NOT NULL,
                event TEXT, output TEXT, confidence TEXT, model_version TEXT,
                latency_ms REAL, fallback_reason TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (appointment_id) REFERENCES appointments(appointment_id)
            );
            CREATE TABLE IF NOT EXISTS noshow_risk_audit (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                score_id INTEGER NOT NULL, reviewer TEXT NOT NULL,
                decision TEXT NOT NULL, notes TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (score_id) REFERENCES noshow_risk_score(score_id)
            );
        """)


def save_booking(data, result):
    from core.validation import validate_input

    safe_data = validate_input(data)
    with closing(connect_db()) as conn, conn:
        appointment_id = _insert_appointment(conn, safe_data)
        score_id = _insert_assessment(conn, appointment_id, result)
    return appointment_id, score_id


def save_appointment(data):
    from core.validation import validate_input

    safe_data = validate_input(data)
    with closing(connect_db()) as conn, conn:
        return _insert_appointment(conn, safe_data)


def _insert_appointment(conn, safe_data):
    cursor = conn.execute(
        "INSERT INTO appointments (status) VALUES (?)", ("BOOKED",)
    )
    appointment_id = cursor.lastrowid
    conn.execute(
        """INSERT INTO noshow_feature_snapshot (appointment_id, features)
                    VALUES (?, ?)""",
        (appointment_id, json.dumps(safe_data)),
    )
    return appointment_id


def save_assessment(appointment_id, result):
    with closing(connect_db()) as conn, conn:
        return _insert_assessment(conn, appointment_id, result)


def _insert_assessment(conn, appointment_id, result):
    cursor = conn.execute(
        """INSERT INTO noshow_risk_score
        (appointment_id, probability, risk_level, confidence, source,
         model_version, human_review, recommendation)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            appointment_id,
            result.get("probability"),
            result["risk_level"],
            result["confidence"],
            result["source"],
            result.get("model_version"),
            int(result["human_review"]),
            result["recommendation"],
        ),
    )
    score_id = cursor.lastrowid
    candidate = result.get("ai_candidate") or result
    safe_output = {
        "probability": candidate.get("probability"),
        "risk_level": candidate.get("risk_level"),
        "final_source": result["source"],
    }
    conn.execute(
        """INSERT INTO noshow_inference_log
        (appointment_id, event, output, confidence, model_version, latency_ms, fallback_reason)
        VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            appointment_id,
            result["source"],
            json.dumps(safe_output),
            candidate.get("confidence"),
            candidate.get("model_version"),
            result["latency_ms"],
            result.get("fallback_reason"),
        ),
    )
    return score_id


def save_review(score_id, decision, corrected_risk=None):
    if decision not in ("ACCEPT", "CORRECT", "REJECT"):
        raise ValueError("Invalid review decision")
    if decision == "CORRECT":
        if corrected_risk not in ("LOW", "MEDIUM", "HIGH"):
            raise ValueError("Select a valid risk level")
    else:
        corrected_risk = None

    with closing(connect_db()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        score = conn.execute(
            "SELECT * FROM noshow_risk_score WHERE score_id = ?", (score_id,)
        ).fetchone()
        if score is None:
            raise ValueError("Risk assessment not found")
        if score["risk_level"] == "UNASSESSED":
            raise ValueError("No risk assessment to review")
        existing = conn.execute(
            "SELECT audit_id FROM noshow_risk_audit WHERE score_id = ?", (score_id,)
        ).fetchone()
        if existing:
            raise ValueError("Assessment already reviewed")
        notes = json.dumps(
            {"original_risk": score["risk_level"], "corrected_risk": corrected_risk}
        )
        cursor = conn.execute(
            """INSERT INTO noshow_risk_audit
            (score_id, reviewer, decision, notes) VALUES (?, ?, ?, ?)""",
            (score_id, "Demo Staff", decision, notes),
        )
        return cursor.lastrowid


def get_appointments():
    with closing(connect_db()) as conn:
        rows = conn.execute("""
            SELECT a.appointment_id, a.status, r.score_id, r.probability,
                   r.risk_level, r.confidence, r.source, r.human_review,
                   r.recommendation, audit.decision AS review_decision,
                   audit.notes AS review_notes
            FROM appointments a
            LEFT JOIN noshow_risk_score r ON a.appointment_id = r.appointment_id
            LEFT JOIN noshow_risk_audit audit ON r.score_id = audit.score_id
            ORDER BY a.appointment_id DESC
        """).fetchall()
        return [dict(row) for row in rows]


def get_logs():
    with closing(connect_db()) as conn:
        rows = conn.execute(
            "SELECT * FROM noshow_inference_log ORDER BY log_id DESC"
        ).fetchall()
        return [dict(row) for row in rows]


if __name__ == "__main__":
    from core.service import assess_appointment

    initialize_database()
    print("Database initialized successfully.")
    sample = {
        "Age": 28,
        "LeadDays": 20,
        "Weekday": 2,
        "BookingHour": 10,
        "PriorAppointments": 5,
        "PriorNoShows": 2,
        "Scholarship": 0,
    }
    appointment_id = save_appointment(sample)
    result = assess_appointment(sample)
    score_id = save_assessment(appointment_id, result)
    print("\nAppointment saved:", appointment_id)
    print("Risk assessment saved:", score_id)
    print("\nSAVED APPOINTMENTS")
    print("-" * 40)
    for appointment in get_appointments():
        print(appointment)
    print("\nINFERENCE LOGS")
    print("-" * 40)
    for log in get_logs():
        print(log)
    print("\nDatabase operations completed successfully.")
