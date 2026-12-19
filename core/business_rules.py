MEDIUM_THRESHOLD = 0.15
HIGH_THRESHOLD = 0.25
REVIEW_MARGIN = 0.03


def get_risk_level(probability):

    if probability >= HIGH_THRESHOLD:
        return "HIGH"

    elif probability >= MEDIUM_THRESHOLD:
        return "MEDIUM"

    else:
        return "LOW"


def get_confidence(probability, missing_count=0):

    distance = min(
        abs(probability - MEDIUM_THRESHOLD), abs(probability - HIGH_THRESHOLD)
    )

    distance = round(distance, 10)

    if distance <= REVIEW_MARGIN or missing_count >= 2:
        return "LOW"

    elif distance <= 0.06:
        return "MEDIUM"

    else:
        return "HIGH"


def get_recommendation(risk_level):

    if risk_level == "HIGH":
        return "Suggest phone confirmation"

    elif risk_level == "MEDIUM":
        return "Suggest additional reminder"

    else:
        return "Standard reminder"


def requires_review(confidence):

    return confidence == "LOW"


if __name__ == "__main__":
    probability = 0.36

    risk = get_risk_level(probability)
    confidence = get_confidence(probability)

    print("BUSINESS RULES CHECK")
    print("-" * 35)

    print("Probability:", probability)
    print("Risk level:", risk)
    print("Confidence:", confidence)
    print("Human review:", requires_review(confidence))
    print("Recommendation:", get_recommendation(risk))
    print("Appointment status: BOOKED")
