"""Assignment 4 tests for the V2 risk cutoffs (TC-40 onwards)."""

import time
from unittest.mock import Mock

import pytest

from core import service
from core.business_rules import get_risk_level


def ai_output(probability):
    return {
        "source": "AI",
        "probability": probability,
        "model_version": "1.0",
        "latency_ms": 5.0,
    }


def assess(appointment, output, **options):
    adapter = Mock(predict=Mock(return_value=output))
    return service.assess_appointment(appointment, adapter=adapter, **options)


@pytest.mark.parametrize(("probability", "expected"), [
    (0.149999, "LOW"), (0.15, "MEDIUM"), (0.249999, "MEDIUM"), (0.25, "HIGH"),
])
def test_TC_40_new_cutoffs_are_inclusive(probability, expected):
    assert get_risk_level(probability) == expected


def test_TC_41_numeric_text_input_is_rejected_without_writes(client, appointment, db_rows, mock_ai):
    response = client.post("/api/predict", json={**appointment, "LeadDays": "20"})

    assert response.status_code == 400
    assert response.get_json() == {"error": "LeadDays must be an integer"}
    assert db_rows("SELECT COUNT(*) AS n FROM appointments") == [{"n": 0}]
    mock_ai.assert_not_called()


@pytest.mark.parametrize("output", [None, [0.30], "0.30", {}])
def test_TC_42_malformed_ai_output_is_reported_as_invalid(appointment, output):
    result = assess(appointment, output)

    assert result["source"] == "RULE"
    assert result["risk_level"] == "HIGH"
    assert result["appointment_status"] == "BOOKED"
    assert result["fallback_reason"] == "Invalid AI output"


def test_TC_43_slow_ai_uses_rule_fallback(appointment):
    def slow_predict(data):
        time.sleep(0.2)
        return ai_output(0.30)

    result = service.assess_appointment(
        appointment, adapter=Mock(predict=slow_predict), timeout_ms=50
    )

    assert result["source"] == "RULE"
    assert result["fallback_reason"] == "AI timeout"
    assert result["risk_level"] == "HIGH"
    assert result["human_review"] is True
    assert result["appointment_status"] == "BOOKED"


def test_TC_44_risk_below_old_cutoff_is_now_high(appointment):
    # V1 returned MEDIUM for 0.30 because its HIGH cutoff was 0.35.
    result = assess(appointment, ai_output(0.30))

    assert result["source"] == "AI"
    assert result["risk_level"] == "HIGH"
    assert result["recommendation"] == "Suggest phone confirmation"


@pytest.mark.parametrize(("probability", "source"), [
    (0.2199, "AI"), (0.22, "RULE"), (0.28, "RULE"), (0.2801, "AI"),
])
def test_TC_45_review_margin_follows_new_high_cutoff(appointment, probability, source):
    result = assess(appointment, ai_output(probability))

    assert result["source"] == source
    assert result["fallback_reason"] == (None if source == "AI" else "Low AI confidence")
