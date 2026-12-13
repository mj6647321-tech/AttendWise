"""Select and export distinct errors from chronological AI predictions."""

import pandas as pd

from core.business_rules import HIGH_THRESHOLD, get_risk_level

INPUTS = [
    "Age", "AgeBand", "LeadDays", "Weekday", "BookingHour", "PriorAppointments",
    "PriorNoShows", "PriorNoShowRate", "Scholarship",
]


def anonymize(scored, split, fold, prefix):
    # Synthetic sequence numbers are local to the evaluation and contain no source IDs.
    rows = scored.sort_values("AppointmentID").reset_index(drop=True)
    public = rows[INPUTS].copy()
    public.insert(0, "appointment_ref", [f"{prefix}-{i:05}" for i in range(1, len(rows) + 1)])
    public.insert(0, "fold", fold)
    public.insert(0, "split", split)
    public["actual_outcome"] = rows["NoShow"].map({0: "Attended", 1: "No-show"})
    public["ai_probability"] = rows["AI"]
    high_risk = rows["AI"] >= HIGH_THRESHOLD
    public["predicted_outcome"] = high_risk.map({False: "Attended", True: "No-show"})
    public["risk_classification"] = rows["AI"].map(get_risk_level)
    return public


def confusion(rows):
    actual = rows["actual_outcome"].eq("No-show")
    predicted = rows["predicted_outcome"].eq("No-show")
    return {
        "records": len(rows),
        "actual_no_shows": int(actual.sum()),
        "false_positives": int((~actual & predicted).sum()),
        "false_negatives": int((actual & ~predicted).sum()),
    }


def select_errors(predictions):
    actual = predictions["actual_outcome"].eq("No-show")
    predicted = predictions["predicted_outcome"].eq("No-show")
    fn, fp = actual & ~predicted, ~actual & predicted
    lead = predictions["LeadDays"]
    holdout = predictions["split"].eq("Final holdout")
    fold4 = predictions["fold"].eq("Fold 4")
    zero_history = predictions["PriorAppointments"].eq(0)
    selected = []

    def select(error_id, group, mask, descending, hypothesis, improvement):
        eligible = predictions.loc[
            mask & ~predictions["appointment_ref"].isin(
                [row["appointment_ref"] for row in selected]
            )
        ]
        if eligible.empty:
            raise ValueError(f"No distinct observed error available for {error_id}: {group}")
        row = eligible.sort_values(
            ["ai_probability", "appointment_ref"], ascending=[not descending, True]
        ).iloc[0].to_dict()
        row["error_id"] = error_id
        row["error_group"] = group
        row["error_type"] = (
            "False negative" if row["actual_outcome"] == "No-show" else "False positive"
        )
        row["hypothesized_cause"] = hypothesis
        row["feasible_improvement"] = improvement
        selected.append(row)

    select(
        "ERR-01", "False negative", fn & predictions["fold"].eq("Fold 1") & lead.between(1, 13),
        False,
        "The earliest model had only 3,235 training rows. Its low score may reflect sparse "
        "coverage of comparable bookings or missing predictors; this case does not establish which.",
        "Test whether a longer historical training window improves recall on later temporal folds.",
    )
    select(
        "ERR-02", "False positive", fp & holdout & lead.between(1, 13), True,
        "The model assigned high risk to an attendee. Similar inputs may represent both outcomes; "
        "the available record does not explain why this patient attended.",
        "Check probability calibration on earlier chronological data and confirm it on a new holdout.",
    )
    select(
        "ERR-03", "Same-day appointment error", fn & lead.eq(0) & holdout, False,
        "Same-day holdout no-shows were uncommon (557 of 13,580), which may make unusual misses "
        "hard to distinguish. The record does not establish the reason for this miss.",
        "Evaluate a same-day calibration or feature set, using only signals available at booking.",
    )
    select(
        "ERR-04", "Rare long-lead appointment error", fn & lead.ge(14) & holdout, False,
        "The final holdout had only 86 bookings with lead time of 14 days or more. Sparse coverage "
        "may make performance estimates unstable; it does not prove what caused this error.",
        "Collect more long-lead examples across later periods and validate risk ranking in that group.",
    )
    select(
        "ERR-05", "Later fold with no prior history", fn & fold4 & zero_history, False,
        "Fold 4 caught none of its 52 no-shows at the HIGH cutoff, and this row has no prior "
        "attendance outcomes. A temporal shift or limited history may matter; neither is isolated here.",
        "Track rolling recall for first-time patients and test a separate cold-start policy prospectively.",
    )
    columns = ["error_id", "error_group", "error_type", *predictions.columns,
               "hypothesized_cause", "feasible_improvement"]
    return pd.DataFrame(selected)[columns]


def export_error_analysis(scored_folds, holdout, groups, output):
    folds = [
        (name, anonymize(scored, "Walk-forward", name, f"WF{index}"))
        for index, (name, scored) in enumerate(scored_folds, start=1)
    ]
    pooled = pd.concat([rows for _, rows in folds], ignore_index=True)
    final = anonymize(holdout, "Final holdout", "", "HO")
    predictions = pd.concat([pooled, final], ignore_index=True)
    if not predictions["appointment_ref"].is_unique:
        raise ValueError("Anonymized appointment references must be unique.")

    errors = select_errors(predictions)
    totals = pd.DataFrame(
        [{"split": name, **confusion(rows)}
         for name, rows in [*folds, ("Walk-forward pooled", pooled), ("Final holdout", final),
                            ("Combined (no overlap)", predictions)]]
    )
    distribution = pd.DataFrame([
        {"split": split, "group": label, **confusion(rows.loc[rows[field].between(low, high)])}
        for split, rows in [("Walk-forward pooled", pooled), ("Final holdout", final)]
        for label, field, low, high in groups
    ])
    output.mkdir(parents=True, exist_ok=True)
    errors.to_csv(output / "error_analysis.csv", index=False)
    totals.to_csv(output / "error_totals.csv", index=False)
    distribution.to_csv(output / "error_distribution.csv", index=False)
    predictions.to_csv(output / "anonymized_predictions.csv", index=False)

    print(f"\nObserved misclassifications (HIGH threshold: {HIGH_THRESHOLD:g})", flush=True)
    observed = ["error_id", "appointment_ref", "split", "fold", "error_type", "actual_outcome",
                "predicted_outcome", "ai_probability", "risk_classification", "error_group"]
    print(errors[observed].to_string(index=False, float_format=lambda value: f"{value:.9f}"))
    print("\nSelected input features")
    print(errors[["error_id", *INPUTS]].to_string(index=False))
    print("\nHypotheses and candidate improvements (not causal findings)")
    for row in errors.itertuples(index=False):
        print(f"{row.error_id} | Hypothesis: {row.hypothesized_cause}")
        print(f"       | Improvement: {row.feasible_improvement}")
    print("\nFalse positives and false negatives")
    print(totals.to_string(index=False))
    print("\nSubgroup error counts (different subgroup dimensions overlap)")
    print(distribution.to_string(index=False))
    print(f"\nError analysis outputs: {output.resolve()}", flush=True)
