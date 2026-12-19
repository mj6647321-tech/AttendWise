import math


REQUIRED_FIELDS = [
    "Age",
    "LeadDays",
    "Weekday",
    "BookingHour",
    "PriorAppointments",
    "PriorNoShows",
    "Scholarship",
]


def validate_fields(data):
    for field in REQUIRED_FIELDS:
        if field not in data:
            raise ValueError(f"Missing field: {field}")

        if type(data[field]) is not int:
            raise ValueError(f"{field} must be an integer")


def validate_ranges(data):

    if not 0 <= data["Age"] <= 120:
        raise ValueError("Invalid patient age")

    if data["LeadDays"] < 0:
        raise ValueError("Lead days cannot be negative")

    if not 0 <= data["Weekday"] <= 6:
        raise ValueError("Invalid weekday")

    if not 0 <= data["BookingHour"] <= 23:
        raise ValueError("Invalid booking hour")

    if data["PriorAppointments"] < 0:
        raise ValueError("Invalid previous appointments")

    if data["PriorNoShows"] < 0:
        raise ValueError("Invalid previous no-shows")

    if data["PriorNoShows"] > data["PriorAppointments"]:
        raise ValueError("No-shows cannot exceed appointments")

    if data["Scholarship"] not in [0, 1]:
        raise ValueError("Scholarship must be 0 or 1")


def validate_input(data):

    validate_fields(data)
    validate_ranges(data)

    return {field: data[field] for field in REQUIRED_FIELDS}


def validate_output(result):

    if not isinstance(result, dict):
        raise ValueError("AI output must be a dictionary")

    probability = result.get("probability")

    if type(probability) not in (int, float):
        raise ValueError("Invalid AI probability")

    if not math.isfinite(probability):
        raise ValueError("Invalid AI probability")

    if not 0 <= probability <= 1:
        raise ValueError("AI probability is out of range")

    if result.get("model_version") != "1.0":
        raise ValueError("Unapproved model version")

    latency = result.get("latency_ms")

    if type(latency) not in (int, float):
        raise ValueError("Invalid latency")

    if not math.isfinite(latency) or latency < 0:
        raise ValueError("Invalid latency")

    return True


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

    print("VALIDATION CHECKS")
    print("-" * 35)

    validate_input(sample)
    print("Valid input: Accepted")

    sample["Age"] = -10

    try:
        validate_input(sample)
    except ValueError as error:
        print("Invalid input: Rejected")
        print("Reason:", error)

    try:
        validate_output({"probability": 1.5})
    except ValueError as error:
        print("Invalid AI output: Rejected")
        print("Reason:", error)
