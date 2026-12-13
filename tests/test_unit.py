import pytest

from core.business_rules import get_risk_level
from core.traditional_method import calculate_rule_risk
from core.validation import validate_input


def test_UT_01_accepts_valid_input_and_keeps_only_features(appointment):
    assert validate_input({**appointment, "extra": "discard"}) == appointment


@pytest.mark.parametrize("age", [-1, 121])
def test_UT_02_rejects_out_of_range_age(appointment, age):
    with pytest.raises(ValueError, match="^Invalid patient age$"):
        validate_input({**appointment, "Age": age})


@pytest.mark.parametrize("age", [True, "28", 28.0, None])
def test_UT_03_rejects_wrong_field_types(appointment, age):
    with pytest.raises(ValueError, match="^Age must be an integer$"):
        validate_input({**appointment, "Age": age})


@pytest.mark.parametrize("field", [
    "Age", "LeadDays", "Weekday", "BookingHour",
    "PriorAppointments", "PriorNoShows", "Scholarship",
])
def test_UT_04_rejects_missing_required_field(appointment, field):
    del appointment[field]
    with pytest.raises(ValueError, match=f"^Missing field: {field}$"):
        validate_input(appointment)


@pytest.mark.parametrize("hour", [0, 23])
def test_UT_05_accepts_booking_hour_boundaries(appointment, hour):
    assert validate_input({**appointment, "BookingHour": hour})["BookingHour"] == hour


@pytest.mark.parametrize("hour", [-1, 24])
def test_UT_06_rejects_hours_outside_boundaries(appointment, hour):
    with pytest.raises(ValueError, match="^Invalid booking hour$"):
        validate_input({**appointment, "BookingHour": hour})


@pytest.mark.parametrize(("prior", "missed"), [(5, 6), (0, 1)])
def test_UT_07_rejects_inconsistent_history(appointment, prior, missed):
    appointment.update(PriorAppointments=prior, PriorNoShows=missed)
    with pytest.raises(ValueError, match="^No-shows cannot exceed appointments$"):
        validate_input(appointment)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("LeadDays", -1, "Lead days cannot be negative"),
    ("Weekday", -1, "Invalid weekday"),
    ("Weekday", 7, "Invalid weekday"),
    ("PriorAppointments", -1, "Invalid previous appointments"),
    ("PriorNoShows", -1, "Invalid previous no-shows"),
    ("Scholarship", 2, "Scholarship must be 0 or 1"),
])
def test_UT_08_rejects_other_invalid_values(appointment, field, value, message):
    with pytest.raises(ValueError, match=f"^{message}$"):
        validate_input({**appointment, field: value})


@pytest.mark.parametrize("probability", [0, 0.199999])
def test_UT_09_classifies_low_risk(probability):
    assert get_risk_level(probability) == "LOW"


@pytest.mark.parametrize("probability", [0.20, 0.349999])
def test_UT_10_classifies_medium_risk(probability):
    assert get_risk_level(probability) == "MEDIUM"


@pytest.mark.parametrize("probability", [0.35, 1])
def test_UT_11_classifies_high_risk(probability):
    assert get_risk_level(probability) == "HIGH"


@pytest.mark.parametrize(("lead_days", "missed", "score", "risk", "reasons"), [
    (6, 0, 0, "LOW", []),
    (7, 0, 1, "LOW", ["Moderate booking lead time"]),
    (13, 1, 3, "MEDIUM", ["Moderate booking lead time", "Previous missed appointments"]),
    (14, 1, 4, "HIGH", ["Long booking lead time", "Previous missed appointments"]),
])
def test_UT_12_scores_traditional_rule_boundaries(
    appointment, lead_days, missed, score, risk, reasons
):
    appointment.update(Age=40, LeadDays=lead_days, PriorNoShows=missed)
    assert calculate_rule_risk(appointment) == {
        "rule_score": score, "risk_level": risk, "source": "RULE", "reasons": reasons,
    }
