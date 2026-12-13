import importlib
import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from ai.adapter import MLScorerAdapter
from core import service


def test_IT_01_predict_validates_request_and_assesses_booking(client, appointment, mock_ai):
    response = client.post("/api/predict", json=appointment)
    assert response.status_code == 200
    result = response.get_json()
    assert result["appointment_id"] > 0
    assert result["score_id"] > 0
    assert result["source"] == "AI"
    assert result["probability"] == 0.72
    assert result["appointment_status"] == "BOOKED"
    mock_ai.assert_called_once_with(appointment)


@pytest.mark.parametrize(("body", "error"), [
    ([], "Invalid JSON input"),
    ({"ai_enabled": "false"}, "ai_enabled must be true or false"),
])
def test_IT_02_rejects_bad_api_payloads(client, mock_ai, body, error):
    response = client.post("/api/predict", json=body)
    assert response.status_code == 400
    assert response.get_json() == {"error": error}
    assert client.get("/api/appointments").get_json() == []
    assert client.get("/api/logs").get_json() == []
    mock_ai.assert_not_called()


def test_IT_03_adapter_translates_request_to_ordered_model_features(appointment, monkeypatch):
    feature_order = [
        "PriorNoShowRate", "AgeBand", "LeadDays", "Weekday",
        "BookingHour", "PriorAppointments", "PriorNoShows",
    ]
    model = Mock(spec_set=["predict_proba"])
    model.predict_proba.return_value = [[0.28, 0.72]]
    loader = Mock(return_value={
        "model": model, "features": feature_order, "model_version": "1.0",
    })
    monkeypatch.setattr("ai.adapter.joblib.load", loader)

    result = MLScorerAdapter().predict(appointment)

    model.predict_proba.assert_called_once()
    frame = model.predict_proba.call_args.args[0]
    expected = pd.DataFrame([[0.4, 2, 20, 2, 10, 5, 2]], columns=feature_order)
    pd.testing.assert_frame_equal(frame, expected)
    assert result["probability"] == 0.72
    assert result["source"] == "AI"
    assert result["model_version"] == "1.0"
    assert result["latency_ms"] >= 0


def test_IT_04_loads_and_caches_the_trained_model():
    service.get_adapter.cache_clear()
    try:
        adapter = service.get_adapter()
        assert isinstance(adapter, MLScorerAdapter)
        assert service.get_adapter() is adapter
        assert adapter.model_version == "1.0"
        assert list(adapter.model.classes_) == [0, 1]
        assert list(adapter.features) == list(adapter.model.feature_names_in_)
        assert len(adapter.features) == 7
    finally:
        service.get_adapter.cache_clear()


def test_IT_05_feature_preparation_uses_only_prior_visits_per_patient(monkeypatch):
    # ai/features.py imports preprocess by its script-level name.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "ai"))
    features = importlib.import_module("ai.features")
    visits = pd.DataFrame({
        "PatientId": [1, 1, 1, 2],
        "Age": [28, 28, 28, 41],
        "NoShow": [1, 0, 0, 0],
        "ScheduledDay": pd.to_datetime(
            ["2016-05-01", "2016-05-03", "2016-05-05", "2016-05-05"], utc=True
        ),
        "AppointmentDay": pd.to_datetime(
            ["2016-05-03", "2016-05-04", "2016-05-06", "2016-05-06"], utc=True
        ),
    })
    monkeypatch.setattr(features, "load_data", lambda: visits.copy())

    prepared = features.prepare_features().set_index(["PatientId", "BookingDate"])
    for patient, date, expected in [
        (1, "2016-05-01", [2, 0, 0, 0.0]),
        (1, "2016-05-03", [2, 0, 0, 0.0]),
        (1, "2016-05-05", [2, 2, 1, 0.5]),
        (2, "2016-05-05", [4, 0, 0, 0.0]),
    ]:
        columns = ["AgeBand", "PriorAppointments", "PriorNoShows", "PriorNoShowRate"]
        assert prepared.loc[(patient, pd.Timestamp(date, tz="UTC")), columns].tolist() == expected


@pytest.mark.parametrize(("probability", "risk", "confidence", "recommendation"), [
    (0.10, "LOW", "HIGH", "Standard reminder"),
    (0.25, "MEDIUM", "MEDIUM", "Suggest additional reminder"),
    (0.72, "HIGH", "HIGH", "Suggest phone confirmation"),
])
def test_IT_06_applies_business_rules_to_ai_assessment(
    appointment, mock_ai, ai_result, probability, risk, confidence, recommendation
):
    ai_result["probability"] = probability
    assert service.assess_appointment(appointment) == {
        **ai_result,
        "risk_level": risk,
        "confidence": confidence,
        "human_review": False,
        "recommendation": recommendation,
        "appointment_status": "BOOKED",
        "fallback_reason": None,
    }


def test_IT_07_persists_appointment_snapshot_and_score(client, db_rows, appointment, mock_ai):
    response = client.post("/api/predict", json=appointment)
    assert response.status_code == 200
    result = response.get_json()
    assert db_rows("SELECT appointment_id, status FROM appointments") == [
        {"appointment_id": result["appointment_id"], "status": "BOOKED"}
    ]
    [snapshot] = db_rows("SELECT appointment_id, features FROM noshow_feature_snapshot")
    assert snapshot["appointment_id"] == result["appointment_id"]
    assert json.loads(snapshot["features"]) == appointment
    assert db_rows(
        "SELECT score_id, appointment_id, probability, risk_level, source FROM noshow_risk_score"
    ) == [{
        "score_id": result["score_id"], "appointment_id": result["appointment_id"],
        "probability": 0.72, "risk_level": "HIGH", "source": "AI",
    }]


def test_IT_08_exposes_persisted_inference_log(client, appointment, mock_ai):
    booking = client.post("/api/predict", json=appointment)
    assert booking.status_code == 200
    response = client.get("/api/logs")
    assert response.status_code == 200
    [record] = response.get_json()
    assert record["appointment_id"] == booking.get_json()["appointment_id"]
    assert record["event"] == "AI"
    assert record["confidence"] == "HIGH"
    assert record["model_version"] == "1.0"
    assert record["latency_ms"] == 12.5
    assert record["fallback_reason"] is None
    assert json.loads(record["output"]) == {
        "probability": 0.72, "risk_level": "HIGH", "final_source": "AI",
    }


@pytest.mark.parametrize(("previous", "missed", "risk", "reason", "review"), [
    (5, 2, "HIGH", "AI is disabled", True),
    (0, 0, "UNASSESSED", "No attendance history", False),
])
def test_IT_09_bookings_use_rule_path_without_calling_ai(
    client, appointment, mock_ai, previous, missed, risk, reason, review
):
    response = client.post("/api/predict", json={
        **appointment, "ai_enabled": previous == 0,
        "PriorAppointments": previous, "PriorNoShows": missed,
    })
    assert response.status_code == 200
    result = response.get_json()
    assert result["source"] == "RULE"
    assert result["risk_level"] == risk
    assert result["fallback_reason"] == reason
    assert result["human_review"] is review
    assert result["probability"] is None
    assert result["appointment_status"] == "BOOKED"
    mock_ai.assert_not_called()


@pytest.mark.parametrize(("decision", "corrected", "saved_correction"), [
    ("ACCEPT", "LOW", None),
    ("CORRECT", "LOW", "LOW"),
    ("REJECT", "LOW", None),
])
def test_IT_10_records_review_preserves_original_and_rejects_duplicate(
    client, db_rows, appointment, mock_ai, decision, corrected, saved_correction
):
    booking = client.post("/api/predict", json=appointment)
    assert booking.status_code == 200
    score_id = booking.get_json()["score_id"]
    payload = {"score_id": score_id, "decision": decision, "corrected_risk": corrected}
    response = client.post("/api/review", json=payload)
    assert response.status_code == 200
    result = response.get_json()
    assert result["message"] == "Review saved successfully"
    duplicate = client.post("/api/review", json=payload)
    assert duplicate.status_code == 400
    assert duplicate.get_json() == {"error": "Assessment already reviewed"}

    [audit] = db_rows("SELECT audit_id, score_id, reviewer, decision, notes FROM noshow_risk_audit")
    assert audit["audit_id"] == result["audit_id"]
    assert audit["score_id"] == score_id
    assert audit["reviewer"] == "Demo Staff"
    assert audit["decision"] == decision
    assert json.loads(audit["notes"]) == {
        "original_risk": "HIGH", "corrected_risk": saved_correction,
    }
    [saved] = client.get("/api/appointments").get_json()
    assert saved["review_decision"] == decision
    assert saved["risk_level"] == "HIGH"
    assert saved["probability"] == 0.72
    assert saved["status"] == "BOOKED"
