"""Build the Assignment 4 test set without looking at any model or rule score."""

from pathlib import Path

import pandas as pd

from ai.features import prepare_features

HERE = Path(__file__).resolve().parent
SEED = 2026
CUTOFF = pd.Timestamp("2016-05-25", tz="UTC")
INPUTS = ["Age", "LeadDays", "Weekday", "BookingHour", "PriorAppointments",
          "PriorNoShows", "Scholarship"]


def unused_pool():
    """Appointments in neither V1's training data nor the A3 evaluation sets."""
    data = prepare_features()
    unused = (data["BookingDate"] < CUTOFF) & (data["AppointmentDay"] >= CUTOFF)
    return data[unused & (data["PriorAppointments"] > 0)].sort_values("AppointmentID")


def build(pool):
    rate = pool["PriorNoShows"] / pool["PriorAppointments"]
    missed = pool["NoShow"] == 1
    misleading_attended = (rate >= 0.5) & (pool["LeadDays"] >= 14) & ~missed
    misleading_missed = (pool["PriorNoShows"] == 0) & (pool["LeadDays"] < 7) & missed
    rare = (pool["PriorAppointments"] >= 5) | (pool["Age"] >= 80) | (pool["PriorNoShows"] >= 2)
    misleading = misleading_attended | misleading_missed
    common = ~rare & ~misleading & (pool["Scholarship"] == 0)

    strata = [
        ("common", common & ~missed, 10),
        ("common", common & missed, 5),
        ("rare", rare & ~misleading & ~missed, 7),
        ("rare", rare & ~misleading & missed, 3),
        ("difficult", misleading_attended, 3),
        ("difficult", misleading_missed, 2),
    ]
    used, parts = set(), []
    for category, mask, size in strata:
        candidates = pool[mask & ~pool["PatientId"].isin(used)].drop_duplicates("PatientId")
        chosen = candidates.sample(size, random_state=SEED)
        used.update(chosen["PatientId"])
        parts.append(chosen.assign(category=category))
    cases = pd.concat(parts, ignore_index=True)
    cases.insert(0, "test_case", [f"N-{i:02d}" for i in range(1, len(cases) + 1)])
    cases["correct_label"] = cases["NoShow"].map({1: "No-show", 0: "Attended"})
    cases[INPUTS] = cases[INPUTS].astype(int)
    return cases[["test_case", "category", *INPUTS, "correct_label"]]


if __name__ == "__main__":
    cases = build(unused_pool())
    cases.to_csv(HERE / "test_set.csv", index=False)
    print(cases.to_string(index=False))
