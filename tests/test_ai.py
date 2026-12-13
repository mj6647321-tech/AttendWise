import json
import math
import socket
from unittest.mock import Mock

import pytest

from ai.adapter import MLScorerAdapter
from core import service
from core.business_rules import get_risk_level
from core.validation import validate_output


@pytest.fixture(scope="module")
def trained_adapter():
    return MLScorerAdapter()


def test_AI_01_predictions_are_consistent(trained_adapter, appointment):
    predictions = [trained_adapter.predict(appointment) for _ in range(3)]
    assert predictions[1]["probability"] == predictions[0]["probability"]
    assert predictions[2]["probability"] == predictions[0]["probability"]
    assert {result["source"] for result in predictions} == {"AI"}
    assert {result["model_version"] for result in predictions} == {"1.0"}


@pytest.mark.parametrize("overrides", [
    {}, {"Age": 2, "LeadDays": 0}, {"Age": 78, "PriorNoShows": 5},
])
def test_AI_02_real_model_produces_valid_probability(trained_adapter, appointment, overrides):
    result = trained_adapter.predict({**appointment, **overrides})
    probability = result["probability"]
    assert type(probability) is float
    assert math.isfinite(probability)
    assert 0 <= probability <= 1
    assert validate_output(result) is True


@pytest.mark.parametrize("overrides", [
    {}, {"LeadDays": 0, "PriorNoShows": 0}, {"LeadDays": 60, "PriorNoShows": 5},
])
def test_AI_03_real_prediction_follows_risk_and_confidence_thresholds(
    trained_adapter, appointment, overrides, inline_executor
):
    data = {**appointment, **overrides}
    probability = trained_adapter.predict(data)["probability"]
    expected_risk = "HIGH" if probability >= 0.35 else "MEDIUM" if probability >= 0.20 else "LOW"
    distance = round(min(abs(probability - 0.20), abs(probability - 0.35)), 10)

    result = service.assess_appointment(data, adapter=trained_adapter)
    assessment = result["ai_candidate"] if distance <= 0.03 else result

    assert assessment["probability"] == probability
    assert assessment["risk_level"] == expected_risk
    assert result["appointment_status"] == "BOOKED"
    if distance <= 0.03:
        assert result["source"] == "RULE"
        assert result["fallback_reason"] == "Low AI confidence"
        assert assessment["confidence"] == "LOW"
        assert result["human_review"] is True
    else:
        assert result["source"] == "AI"
        assert result["fallback_reason"] is None
        assert result["confidence"] == ("MEDIUM" if distance <= 0.06 else "HIGH")
        assert result["human_review"] is False


@pytest.mark.parametrize(("probability", "expected"), [
    (0.199999, "LOW"), (0.20, "MEDIUM"), (0.349999, "MEDIUM"), (0.35, "HIGH"),
])
def test_AI_03_policy_has_inclusive_risk_cutoffs(probability, expected):
    # Exact cutoffs are a policy contract, independent of the model's discrete outputs.
    assert get_risk_level(probability) == expected


@pytest.mark.parametrize("overrides", [
    {"Age": 0, "LeadDays": 0, "BookingHour": 0, "Weekday": 0,
     "PriorAppointments": 0, "PriorNoShows": 0},
    {"Age": 120, "LeadDays": 365, "BookingHour": 23, "Weekday": 6,
     "PriorAppointments": 100, "PriorNoShows": 100},
])
def test_AI_04_real_model_handles_boundary_features(trained_adapter, appointment, overrides):
    result = trained_adapter.predict({**appointment, **overrides})
    assert validate_output(result) is True
    assert result["source"] == "AI"


def test_AI_05_identifiers_do_not_affect_inference_or_enter_storage(
    trained_adapter, client, db_rows, appointment, inline_executor, monkeypatch
):
    private_fields = {
        "PatientId": "synthetic-private-id-451",
        "PatientName": "synthetic-private-name-451",
        "Email": "synthetic-private-451@example.invalid",
    }
    enriched = {**appointment, **private_fields}
    network = Mock(side_effect=AssertionError("Unexpected outbound network operation"))
    for operation in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "create_connection"):
        monkeypatch.setattr(socket, operation, network)
    for operation in ("connect", "connect_ex", "send", "sendall", "sendto", "sendmsg"):
        if hasattr(socket.socket, operation):
            monkeypatch.setattr(socket.socket, operation, network)

    assert trained_adapter.predict(enriched)["probability"] == (
        trained_adapter.predict(appointment)["probability"]
    )
    monkeypatch.setattr(service, "get_adapter", lambda: trained_adapter)

    response = client.post("/api/predict", json=enriched)
    assert response.status_code == 200
    result = response.get_json()
    assert (result.get("ai_candidate") or result)["source"] == "AI"
    [snapshot] = db_rows("SELECT features FROM noshow_feature_snapshot")
    assert json.loads(snapshot["features"]) == appointment
    log_response = client.get("/api/logs")
    assert log_response.status_code == 200
    [log] = log_response.get_json()
    [stored_log] = db_rows("SELECT * FROM noshow_inference_log")
    assert log == stored_log
    assert log["appointment_id"] == result["appointment_id"]
    assert set(log) == {
        "log_id", "appointment_id", "event", "output", "confidence", "model_version",
        "latency_ms", "fallback_reason", "created_at",
    }
    log_output = json.loads(log["output"])
    assert set(log_output) == {"probability", "risk_level", "final_source"}
    for feature in appointment:
        assert feature not in json.dumps(log)

    recorded = [result, snapshot, log, client.get("/api/appointments").get_json()]
    serialized = json.dumps(recorded)
    for field, private_value in private_fields.items():
        assert field not in serialized
        assert private_value not in serialized
    print(f"\nRK7 | HTTP {response.status_code} | Real-model inference: AI")
    print(f"Outbound DNS/socket attempts: {network.call_count}")
    print(f"Stored and returned log output fields: {', '.join(sorted(log_output))}")
    print(f"Internal appointment reference retained: {log['appointment_id']}")
    print("Synthetic identifiers absent from responses, feature snapshot and inference log.")
    network.assert_not_called()
