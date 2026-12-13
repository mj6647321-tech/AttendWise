import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from functools import lru_cache

from ai.adapter import MLScorerAdapter
from core.business_rules import (
    get_confidence,
    get_recommendation,
    get_risk_level,
    requires_review,
)
from core.traditional_method import calculate_rule_risk
from core.validation import validate_input, validate_output

executor = ThreadPoolExecutor(max_workers=2)


@lru_cache(maxsize=1)
def get_adapter():
    return MLScorerAdapter()


def predict_with_ai(data, adapter=None):
    if adapter is None:
        adapter = get_adapter()

    return adapter.predict(data)


def fallback(data, reason, latency=0, candidate=None):

    result = calculate_rule_risk(data)

    result["probability"] = None
    result["model_version"] = None
    result["confidence"] = "NOT APPLICABLE"
    result["fallback_reason"] = reason
    result["latency_ms"] = round(latency, 2)
    result["human_review"] = True
    result["ai_candidate"] = candidate
    result["recommendation"] = get_recommendation(result["risk_level"])
    result["appointment_status"] = "BOOKED"

    return result


def assess_appointment(data, ai_enabled=True, adapter=None, timeout_ms=300):

    data = validate_input(data)

    # No attendance history available
    if data["PriorAppointments"] == 0:
        return {
            "probability": None,
            "risk_level": "UNASSESSED",
            "source": "RULE",
            "model_version": None,
            "confidence": "NOT APPLICABLE",
            "latency_ms": 0,
            "human_review": False,
            "recommendation": "Standard reminder",
            "fallback_reason": "No attendance history",
            "appointment_status": "BOOKED",
        }

    # AI switched off
    if not ai_enabled:
        return fallback(data, "AI is disabled")

    start = time.perf_counter()

    future = None

    try:
        future = executor.submit(predict_with_ai, data, adapter)
        result = future.result(timeout=timeout_ms / 1000)

        validate_output(result)

        probability = result["probability"]

        risk = get_risk_level(probability)
        confidence = get_confidence(probability)

        result["risk_level"] = risk
        result["confidence"] = confidence
        result["human_review"] = requires_review(confidence)
        result["recommendation"] = get_recommendation(risk)
        result["appointment_status"] = "BOOKED"
        result["fallback_reason"] = None

        # Use traditional rules for uncertain predictions
        if confidence == "LOW":
            elapsed = (time.perf_counter() - start) * 1000

            return fallback(data, "Low AI confidence", elapsed, result)

        return result

    except TimeoutError:
        if future is None:
            elapsed = (time.perf_counter() - start) * 1000
            return fallback(data, "AI unavailable", elapsed)
        future.cancel()

        elapsed = (time.perf_counter() - start) * 1000

        return fallback(data, "AI timeout", elapsed)

    except ValueError:
        elapsed = (time.perf_counter() - start) * 1000

        return fallback(data, "Invalid AI output", elapsed)

    except Exception:  # noqa: BLE001
        elapsed = (time.perf_counter() - start) * 1000

        return fallback(data, "AI unavailable", elapsed)


if __name__ == "__main__":
    sample = {
        "Age": 28,
        "LeadDays": 20,
        "Weekday": 2,
        "BookingHour": 10,
        "PriorAppointments": 5,
        "PriorNoShows": 2,
        "Scholarship": 0,
    }

    print("\nTEST 1: AI ENABLED")
    print("-" * 40)

    result = assess_appointment(sample)

    for key, value in result.items():
        print(key, ":", value)

    print("\nTEST 2: AI DISABLED")
    print("-" * 40)

    result = assess_appointment(sample, ai_enabled=False)

    for key, value in result.items():
        print(key, ":", value)
