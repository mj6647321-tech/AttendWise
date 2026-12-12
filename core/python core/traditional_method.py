def calculate_rule_risk(data):
    score = 0
    reasons = []

    if data["LeadDays"] >= 14:
        score += 2
        reasons.append("Long booking lead time")
    elif data["LeadDays"] >= 7:
        score += 1
        reasons.append("Moderate booking lead time")

    if data["PriorNoShows"] > 0:
        score += 2
        reasons.append("Previous missed appointments")

    if 13 <= data["Age"] <= 35:
        score += 1
        reasons.append("Age group risk factor")

    if data["Scholarship"] == 1:
        score += 1
        reasons.append("Welfare programme indicator")

    if score >= 4:
        risk = "HIGH"
    elif score >= 2:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "rule_score": score,
        "risk_level": risk,
        "source": "RULE",
        "reasons": reasons,
    }


if __name__ == "__main__":
    sample = {"Age": 28, "LeadDays": 20, "PriorNoShows": 2, "Scholarship": 0}

    result = calculate_rule_risk(sample)

    print("TRADITIONAL RISK ASSESSMENT")
    print("-" * 35)

    for key, value in result.items():
        print(key, ":", value)
