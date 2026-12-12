from flask import Flask, jsonify, render_template, request

from core.service import assess_appointment, get_adapter
from core.validation import validate_input
from storage.database import (
    get_appointments,
    get_logs,
    initialize_database,
    save_appointment,
    save_assessment,
    save_review,
)

app = Flask(__name__)
initialize_database()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON input"}), 400
    ai_enabled = payload.get("ai_enabled", True)
    if type(ai_enabled) is not bool:
        return jsonify({"error": "ai_enabled must be true or false"}), 400
    try:
        data = validate_input(payload)
        appointment_id = save_appointment(data)
        result = assess_appointment(data, ai_enabled=ai_enabled)
        score_id = save_assessment(appointment_id, result)
        result["appointment_id"] = appointment_id
        result["score_id"] = score_id
        return jsonify(result)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


@app.route("/api/appointments")
def appointments():
    return jsonify(get_appointments())


@app.route("/api/logs")
def logs():
    return jsonify(get_logs())


@app.route("/api/review", methods=["POST"])
def review():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid input"}), 400
    score_id = data.get("score_id")
    if type(score_id) is not int or score_id <= 0:
        return jsonify({"error": "Invalid score ID"}), 400
    try:
        audit_id = save_review(
            score_id, data.get("decision"), data.get("corrected_risk")
        )
        return jsonify({"message": "Review saved successfully", "audit_id": audit_id})
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    try:
        get_adapter()
        print("AI model loaded successfully.")
    except Exception:  # noqa: BLE001
        print("AI unavailable. Fallback mode available.")
    print("AttendWise backend starting...")
    app.run(host="127.0.0.1", port=5000, debug=False)
