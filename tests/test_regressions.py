from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from core import service
from storage import database


def test_FI_06_unavailable_executor_uses_traditional_fallback(appointment, monkeypatch):
    executor = ThreadPoolExecutor(max_workers=1)
    executor.shutdown()
    monkeypatch.setattr(service, "executor", executor)

    result = service.assess_appointment(appointment)

    assert result["source"] == "RULE"
    assert result["fallback_reason"] == "AI unavailable"
    assert result["appointment_status"] == "BOOKED"
    assert result["risk_level"] == "HIGH"
    assert result["human_review"] is True


def test_IT_11_failed_assessment_write_rolls_back_entire_booking(
    client, flask_app, appointment, db_rows, mock_ai, monkeypatch
):
    monkeypatch.setitem(flask_app.config, "PROPAGATE_EXCEPTIONS", False)
    with closing(database.connect_db()) as connection, connection:
        connection.execute("""
            CREATE TRIGGER reject_inference_log
            BEFORE INSERT ON noshow_inference_log
            BEGIN
                SELECT RAISE(ABORT, 'injected inference log write failure');
            END
        """)

    response = client.post("/api/predict", json=appointment)

    assert 500 <= response.status_code < 600
    mock_ai.assert_called_once_with(appointment)
    [counts] = db_rows("""
        SELECT (SELECT COUNT(*) FROM appointments) AS appointments,
               (SELECT COUNT(*) FROM noshow_feature_snapshot) AS snapshots,
               (SELECT COUNT(*) FROM noshow_risk_score) AS scores,
               (SELECT COUNT(*) FROM noshow_inference_log) AS logs
    """)
    assert counts == {"appointments": 0, "snapshots": 0, "scores": 0, "logs": 0}
