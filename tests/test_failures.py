from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from threading import Event
from unittest.mock import Mock

import pytest

from core import service
from ai import adapter


def assert_booked_fallback(result, reason):
    assert result["fallback_reason"] == reason
    assert result["source"] == "RULE"
    assert result["risk_level"] == "HIGH"
    assert result["rule_score"] == 5
    assert result["human_review"] is True
    assert result["appointment_status"] == "BOOKED"
    assert result["probability"] is None
    assert result["model_version"] is None
    assert result["confidence"] == "NOT APPLICABLE"
    assert result["recommendation"] == "Suggest phone confirmation"
    assert result["latency_ms"] >= 0


def report_response(test_id, injected_failure, response):
    result = response.get_json()
    print(f"\n{test_id} | Injected failure: {injected_failure}")
    print(f"HTTP {response.status_code} | Response: {result}")
    print(
        f"Rule score: {result.get('rule_score', 'N/A')} | "
        f"Risk: {result.get('risk_level', 'N/A')} | "
        f"Source: {result.get('source', 'N/A')}"
    )
    print(
        f"Fallback: {'yes' if result.get('fallback_reason') else 'no'} | "
        f"Reason: {result.get('fallback_reason', 'N/A')} | "
        f"Human review: {result.get('human_review', 'N/A')} | "
        f"Appointment status: {result.get('appointment_status', 'N/A')}"
    )
    return result


def assert_persisted_fallback(client, result):
    [booking] = client.get("/api/appointments").get_json()
    [log] = client.get("/api/logs").get_json()
    print(
        f"Saved appointment: {booking['status']} | "
        f"Saved review flag: {booking['human_review']} | "
        f"Inference log: {log['event']} / {log['fallback_reason']}"
    )
    assert booking["appointment_id"] == log["appointment_id"] == result["appointment_id"]
    assert booking["score_id"] == result["score_id"]
    assert booking["status"] == "BOOKED"
    assert booking["source"] == "RULE"
    assert booking["risk_level"] == "HIGH"
    assert booking["human_review"] == 1
    assert log["event"] == "RULE"
    assert log["fallback_reason"] == result["fallback_reason"]


def test_FI_01_missing_model_falls_back(
    client, appointment, monkeypatch, tmp_path, inline_executor
):
    monkeypatch.setattr(adapter, "BASE_DIR", tmp_path)
    monkeypatch.setattr(service, "get_adapter", adapter.MLScorerAdapter)
    assert not (tmp_path / "models" / "attendwise_model.pkl").exists()

    response = client.post("/api/predict", json=appointment)
    result = report_response("FI-01", "Model file absent from temporary model directory", response)

    assert response.status_code == 200
    assert_booked_fallback(result, "AI unavailable")
    assert result["ai_candidate"] is None
    assert_persisted_fallback(client, result)


def test_FI_02_timeout_cancels_future_and_falls_back(client, appointment, monkeypatch):
    pending = Future()
    future = Mock(spec_set=["result", "cancel"], wraps=pending)
    executor = Mock(spec_set=["submit"])
    executor.submit.return_value = future
    monkeypatch.setattr(service, "executor", executor)
    monkeypatch.setattr(
        "app.assess_appointment", partial(service.assess_appointment, timeout_ms=25)
    )

    response = client.post("/api/predict", json=appointment)
    result = report_response("FI-02", "Inference future left pending past 25 ms", response)
    print(f"Inference future cancelled: {pending.cancelled()}")

    assert response.status_code == 200
    executor.submit.assert_called_once_with(service.predict_with_ai, appointment, None)
    future.result.assert_called_once_with(timeout=0.025)
    future.cancel.assert_called_once_with()
    assert pending.cancelled()
    assert_booked_fallback(result, "AI timeout")
    assert result["ai_candidate"] is None
    assert_persisted_fallback(client, result)


@pytest.mark.parametrize(
    "probability", [-0.1, 1.1, 1.5, float("nan"), float("inf"), "0.72", True]
)
def test_FI_03_invalid_probability_falls_back(
    client, appointment, ai_result, mock_ai, probability
):
    ai_result["probability"] = probability
    response = client.post("/api/predict", json=appointment)
    result = report_response("FI-03", f"AI probability = {probability!r}", response)

    assert response.status_code == 200
    mock_ai.assert_called_once_with(appointment)
    assert_booked_fallback(result, "Invalid AI output")
    assert result["ai_candidate"] is None
    assert_persisted_fallback(client, result)


def test_FI_04_unexpected_inference_exception_falls_back(appointment, mock_ai):
    mock_ai.side_effect = RuntimeError("synthetic inference failure")
    result = service.assess_appointment(appointment)
    mock_ai.assert_called_once_with(appointment)
    assert_booked_fallback(result, "AI unavailable")
    assert result["ai_candidate"] is None


def test_FI_05_low_confidence_preserves_candidate_and_logs_fallback(
    client, appointment, ai_result, mock_ai
):
    ai_result["probability"] = 0.15
    response = client.post("/api/predict", json=appointment)
    assert response.status_code == 200
    result = response.get_json()
    assert_booked_fallback(result, "Low AI confidence")
    assert result["ai_candidate"] == {
        **ai_result,
        "risk_level": "MEDIUM",
        "confidence": "LOW",
        "human_review": True,
        "recommendation": "Suggest additional reminder",
        "appointment_status": "BOOKED",
        "fallback_reason": None,
    }
    [entry] = client.get("/api/logs").get_json()
    assert entry["appointment_id"] == result["appointment_id"]
    assert entry["event"] == "RULE"
    assert entry["fallback_reason"] == "Low AI confidence"
    assert entry["confidence"] == "LOW"
    assert entry["model_version"] == "1.0"


def test_FI_07_malformed_appointment_is_rejected_without_writes(
    client, appointment, db_rows, mock_ai
):
    response = client.post("/api/predict", json={**appointment, "PriorNoShows": 6})
    result = report_response("FI-07", "PriorNoShows=6 with PriorAppointments=5", response)
    [counts] = db_rows("""
        SELECT (SELECT COUNT(*) FROM appointments) AS appointments,
               (SELECT COUNT(*) FROM noshow_feature_snapshot) AS snapshots,
               (SELECT COUNT(*) FROM noshow_risk_score) AS scores,
               (SELECT COUNT(*) FROM noshow_inference_log) AS logs,
               (SELECT COUNT(*) FROM noshow_risk_audit) AS reviews
    """)
    print(f"Rows after rejection: {counts} | AI calls: {mock_ai.call_count}")

    assert response.status_code == 400
    assert result == {"error": "No-shows cannot exceed appointments"}
    assert counts == {
        "appointments": 0, "snapshots": 0, "scores": 0, "logs": 0, "reviews": 0,
    }
    mock_ai.assert_not_called()


def test_FI_08_RK9_concurrent_timeouts_saturate_workers_but_fallback_returns(
    appointment, ai_result, monkeypatch
):
    release = Event()
    entered = [Event(), Event()]

    def blocked_predict(started, data):
        started.set()
        if not release.wait(timeout=30):
            raise RuntimeError("Test did not release its blocked worker")
        return ai_result.copy()

    running_adapters = [
        Mock(predict=partial(blocked_predict, started)) for started in entered
    ]
    queued_adapters = [Mock(), Mock()]
    worker_futures = {}

    with ThreadPoolExecutor(max_workers=2) as executor, ThreadPoolExecutor(max_workers=2) as callers:
        submit_worker = executor.submit

        def track_submission(function, data, adapter):
            future = submit_worker(function, data, adapter)
            worker_futures[adapter] = future
            return future

        monkeypatch.setattr(executor, "submit", track_submission)
        monkeypatch.setattr(service, "executor", executor)

        try:
            first_wave = [
                callers.submit(service.assess_appointment, appointment, adapter=adapter)
                for adapter in running_adapters
            ]
            assert all(started.wait(timeout=5) for started in entered)
            for request in first_wave:
                result = request.result(timeout=10)
                assert_booked_fallback(result, "AI timeout")
                print(
                    f"\nRK9 | Occupied worker request: {result['source']} / "
                    f"{result['fallback_reason']} in {result['latency_ms']:.2f} ms; "
                    f"status={result['appointment_status']}, review={result['human_review']}"
                )
            running_after_timeout = [
                worker_futures[adapter].running() for adapter in running_adapters
            ]
            print(f"Original AI jobs still running after client timeout: {running_after_timeout}")
            assert all(running_after_timeout)

            second_wave = [
                callers.submit(service.assess_appointment, appointment, adapter=adapter)
                for adapter in queued_adapters
            ]
            for request in second_wave:
                result = request.result(timeout=10)
                assert_booked_fallback(result, "AI timeout")
                print(
                    f"RK9 | Saturated executor request: {result['source']} / "
                    f"{result['fallback_reason']} in {result['latency_ms']:.2f} ms; "
                    f"status={result['appointment_status']}, review={result['human_review']}"
                )
            assert all(worker_futures[adapter].running() for adapter in running_adapters)
            cancelled = [worker_futures[adapter].cancelled() for adapter in queued_adapters]
            print(f"Queued AI jobs cancelled before starting: {cancelled}")
            assert all(cancelled)
        finally:
            release.set()

        for adapter in running_adapters:
            assert worker_futures[adapter].result(timeout=5) == ai_result
        for adapter in queued_adapters:
            adapter.predict.assert_not_called()
        recovered_adapter = Mock(predict=Mock(return_value=ai_result.copy()))
        recovered = service.assess_appointment(appointment, adapter=recovered_adapter)
        assert recovered["source"] == "AI"
        assert recovered["fallback_reason"] is None
        assert recovered["appointment_status"] == "BOOKED"
        print(f"After releasing both workers: {recovered['source']} inference recovered.")
