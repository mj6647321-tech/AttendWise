"""Compare V0 (rules), V1 (A3 commit) and V2 (working copy) on the A4 test set.

Run from the project root:  python -m evaluation.a4.compare
Add --large to also score every unused appointment with attendance history.
V1 is extracted from Git, so the three versions run on this machine with the same cases.
"""

import argparse
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import pandas as pd

from evaluation.a4.make_test_set import INPUTS, unused_pool

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A3_COMMIT = "1eca15d53ae6340c101389ec218ef45fb64c9bbd"
RUNS = {"V0": 1, "V1": 3, "V2": 3}


def extract_a3(target, reference):
    archive = subprocess.run(
        ["git", "archive", reference, "ai", "core", "models"],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(target, filter="data")


def score(cases, version, folder):
    completed = subprocess.run(
        [sys.executable, str(HERE / "worker.py"), "V0" if version == "V0" else "AI"],
        input=json.dumps(cases[INPUTS].to_dict("records")),
        cwd=folder, check=True, capture_output=True, text=True,
    )
    return pd.DataFrame(json.loads(completed.stdout))


def run_versions(cases, folders, runs):
    rows = []
    for version, count in runs.items():
        for run in range(1, count + 1):
            scored = pd.concat([cases.reset_index(drop=True),
                                score(cases, version, folders[version])], axis=1)
            scored.insert(1, "version", version)
            scored.insert(2, "run", run)
            rows.append(scored)
    results = pd.concat(rows, ignore_index=True)
    results["prediction"] = results["output"].eq("HIGH").map({True: "No-show", False: "Attended"})
    results["result"] = (
        results["prediction"].eq(results["correct_label"]).map({True: "PASS", False: "FAIL"})
    )
    return results


def ratio(part, whole):
    return f"{part}/{whole} ({part / whole:.1%})" if whole else "0/0 (undefined)"


def class_measures(rows, label):
    predicted, actual = rows["prediction"].eq(label), rows["correct_label"].eq(label)
    hits = int((predicted & actual).sum())
    return ratio(hits, int(predicted.sum())), ratio(hits, int(actual.sum()))


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def summary_rows(results):
    versions = list(RUNS)
    first = {v: results[(results["version"] == v) & (results["run"] == 1)] for v in versions}
    all_runs = {v: results[results["version"] == v] for v in versions}
    passed = {v: first[v]["result"].eq("PASS") for v in versions}
    rows = [["Pass rate, all cases (each run)"] + [
        "; ".join(ratio(int(g["result"].eq("PASS").sum()), len(g))
                  for _, g in all_runs[v].groupby("run")) for v in versions]]
    for category in ("common", "rare", "difficult"):
        rows.append([f"Pass rate: {category}"] + [
            ratio(int((passed[v] & first[v]["category"].eq(category)).sum()),
                  int(first[v]["category"].eq(category).sum())) for v in versions])
    for label in ("No-show", "Attended"):
        values = [class_measures(first[v], label) for v in versions]
        rows.append([f"Precision: {label}"] + [value[0] for value in values])
        rows.append([f"Recall: {label}"] + [value[1] for value in values])
    consistency = []
    for v in versions:
        same = all_runs[v].groupby("test_case")["result"].nunique().eq(1)
        consistency.append("Fixed rules" if v == "V0" else ratio(int(same.sum()), len(same)))
    rows.append(["Same pass/fail in all runs", *consistency])
    rows.append(["Fallback used"] + [
        "Not applicable" if v == "V0"
        else ratio(int(first[v]["fallback_reason"].notna().sum()), len(first[v]))
        for v in versions])
    rows.append(["Median response time"] + [
        f"{first[v]['response_time_ms'].median():.3f} ms" for v in versions])
    rows.append(["Slowest response time"] + [
        f"{first[v]['response_time_ms'].max():.3f} ms" for v in versions])
    rows.append(["Computing time per 1,000 requests"] + [
        f"{first[v]['response_time_ms'].mean():.2f} s" for v in versions])
    return rows


def change_table(results, new, old):
    first = results[results["run"] == 1].pivot(
        index="test_case", columns="version", values="result")
    counts = [[int(((first[new] == a) & (first[old] == b)).sum()) for b in ("PASS", "FAIL")]
              for a in ("PASS", "FAIL")]
    return table(["", f"{old} passed", f"{old} failed"],
                 [[f"{new} passed", *counts[0]], [f"{new} failed", *counts[1]]])


def case_table(results):
    first = results[results["run"] == 1]
    rows = []
    for case, group in first.groupby("test_case"):
        by_version = group.set_index("version")
        info = group.iloc[0]
        rows.append([
            case, info["category"],
            f"{info['Age']} / {info['LeadDays']} / "
            f"{info['PriorAppointments']} / {info['PriorNoShows']}",
            info["correct_label"], int(by_version.loc["V0", "rule_score"]),
            f"{by_version.loc['V2', 'ai_probability']:.3f}",
            *[f"{by_version.loc[v, 'output']} {by_version.loc[v, 'result']}"
              + (" (rule)" if v != "V0" and by_version.loc[v, "source"] == "RULE" else "")
              for v in RUNS],
        ])
    return table(["Case", "Type", "Age / lead / prior / missed", "Actual", "Rule score",
                  "AI probability", "V0", "V1", "V2"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-ref", default=A3_COMMIT, help="Git commit or tag of V1")
    parser.add_argument("--large", action="store_true")
    options = parser.parse_args()
    output = HERE / "results"
    output.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory() as folder:
        extract_a3(folder, options.v1_ref)
        folders = {"V0": folder, "V1": folder, "V2": ROOT}
        cases = pd.read_csv(HERE / "test_set.csv")
        results = run_versions(cases, folders, RUNS)
        results.to_csv(output / "results.csv", index=False)
        header = ["Measure", "V0 Traditional", "V1 AI (A3)", "V2 AI (A4)"]
        report = "\n\n".join([
            "# Assignment 4 measured results", table(header, summary_rows(results)),
            "## V2 against V0", change_table(results, "V2", "V0"),
            "## V2 against V1", change_table(results, "V2", "V1"),
            "## Every case (run 1)",
            "`(rule)` means the app used its rule fallback instead of the AI score.",
            case_table(results),
        ]) + "\n"
        (output / "summary.md").write_text(report, encoding="utf-8")
        print(report)

        if options.large:
            pool = unused_pool().copy()
            pool[INPUTS] = pool[INPUTS].astype(int)
            pool["test_case"] = [f"L-{i:04d}" for i in range(1, len(pool) + 1)]
            pool["category"] = "unused pool"
            pool["correct_label"] = pool["NoShow"].map({1: "No-show", 0: "Attended"})
            pool = pool[["test_case", "category", *INPUTS, "correct_label"]]
            large = run_versions(pool, folders, {"V0": 1, "V1": 1, "V2": 1})
            large.to_csv(output / "large_results.csv", index=False)
            rows = []
            for version, group in large.groupby("version"):
                precision, recall = class_measures(group, "No-show")
                passes = int(group["result"].eq("PASS").sum())
                flagged = int(group["prediction"].eq("No-show").sum())
                rows.append([version, ratio(passes, len(group)), precision, recall,
                             ratio(flagged, len(group))])
            text = "# Extra check on all unused appointments with history\n\n" + table(
                ["Version", "Pass rate", "No-show precision", "No-show recall", "Flagged HIGH"],
                rows) + "\n"
            (output / "large_summary.md").write_text(text, encoding="utf-8")
            print(text)


if __name__ == "__main__":
    main()
