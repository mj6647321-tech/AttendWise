"""Evaluate the AttendWise scorers on chronological appointment windows."""

import argparse
import ctypes
import io
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from ai.adapter import MLScorerAdapter
from ai.features import FEATURES, prepare_features
from core.business_rules import HIGH_THRESHOLD
from core.traditional_method import calculate_rule_risk

ROOT = Path(__file__).resolve().parents[1]
DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/joniarroba/noshowappointments"
SEED = 42
TOP_FRACTION = 0.20
METHODS = ("Traditional", "AI")
FINAL_START = pd.Timestamp("2016-05-25", tz="UTC")
WINDOWS = (
    ("Fold 1", "2016-05-02", "2016-05-09", 17427),
    ("Fold 2", "2016-05-09", "2016-05-16", 15639),
    ("Fold 3", "2016-05-16", "2016-05-23", 11406),
    ("Fold 4", "2016-05-23", "2016-05-25", 1564),
)
EXPECTED_POOLED = 46036
EXPECTED_HOLDOUT = 22965
MODEL_PARAMS = {
    "max_iter": 100,
    "learning_rate": 0.1,
    "max_depth": 5,
    "early_stopping": False,
    "random_state": SEED,
}
RULE_FIELDS = ("Age", "LeadDays", "PriorNoShows", "Scholarship")
LATENCY_FIELDS = (*RULE_FIELDS, "Weekday", "BookingHour", "PriorAppointments")
GROUPS = (
    ("Same-day", "LeadDays", 0, 0),
    ("Lead time 1–6 days", "LeadDays", 1, 6),
    ("Lead time 7–13 days", "LeadDays", 7, 13),
    ("Lead time 14+ days", "LeadDays", 14, np.inf),
    ("No prior appointments", "PriorAppointments", 0, 0),
    ("5+ prior appointments", "PriorAppointments", 5, np.inf),
    ("Age 0–17", "Age", 0, 17),
    ("Age 18–35", "Age", 18, 35),
    ("Age 36–59", "Age", 36, 59),
    ("Age 60+", "Age", 60, np.inf),
)


def public_csv():
    with urllib.request.urlopen(DATASET_URL, timeout=60) as response:
        contents = response.read()
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        csv_name, = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        return io.BytesIO(archive.read(csv_name))


def partition(data):
    if data["AppointmentID"].isna().any() or not data["AppointmentID"].is_unique:
        raise ValueError("Cleaned data must have exactly one row per appointment ID.")
    if data[FEATURES + ["NoShow"]].isna().any().any():
        raise ValueError("Model inputs and outcome must be complete.")
    if (data["BookingDate"] > data["AppointmentDay"]).any():
        raise ValueError("A booking occurs after its appointment date.")

    def select(name, start, end, count):
        train = data.loc[data["AppointmentDay"] < start]
        test = data.loc[data["BookingDate"] >= start]
        if end is not None:
            test = test.loc[
                (test["BookingDate"] < end) & (test["AppointmentDay"] < FINAL_START)
            ]
        if len(test) != count or train.empty or train["NoShow"].nunique() != 2:
            raise ValueError(f"{name}: expected {count} evaluation rows and two training classes.")
        if train["AppointmentDay"].max() >= test["BookingDate"].min():
            raise ValueError(f"{name}: training outcomes do not precede evaluation bookings.")
        return name, train, test

    folds = [
        select(name, pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), size)
        for name, start, end, size in WINDOWS
    ]
    final = select("Final holdout", FINAL_START, None, EXPECTED_HOLDOUT)
    pooled_ids = pd.Index(np.concatenate([test["AppointmentID"] for _, _, test in folds]))
    if len(pooled_ids) != EXPECTED_POOLED or not pooled_ids.is_unique:
        raise ValueError("Walk-forward evaluation windows must contain 46,036 distinct IDs.")
    if len(pooled_ids.intersection(final[2]["AppointmentID"])):
        raise ValueError("Walk-forward evaluation overlaps the final holdout.")
    return folds, final


def train_and_score(name, train, test):
    model = HistGradientBoostingClassifier(**MODEL_PARAMS)
    start = time.perf_counter()
    model.fit(train[FEATURES], train["NoShow"])
    elapsed = time.perf_counter() - start
    if model.n_iter_ != MODEL_PARAMS["max_iter"]:
        raise RuntimeError(f"{name}: unexpected iteration count {model.n_iter_}.")

    scored = test[["AppointmentID", "PatientId", "NoShow", "Age", "Scholarship",
                   *FEATURES]].copy()
    scored["Traditional"] = [
        calculate_rule_risk(row)["rule_score"]
        for row in test[list(RULE_FIELDS)].to_dict("records")
    ]
    scored["AI"] = model.predict_proba(test[FEATURES])[:, 1]
    buffer = io.BytesIO()
    joblib.dump({"model": model, "features": FEATURES, "model_version": "1.0"}, buffer)
    training = {
        "split": name,
        "training_records": len(train),
        "evaluation_records": len(test),
        "training_seconds": elapsed,
        "iterations": model.n_iter_,
        "evaluation_model_bytes": buffer.tell(),
    }
    return scored, model, training


def ranked_order(data, method):
    # Appointment ID resolves score ties. Outcomes are never used for ordering.
    return np.lexsort((data["AppointmentID"].to_numpy(), -data[method].to_numpy()))


def recall_top_20(ranked_labels, ranked_weights):
    positives = np.dot(ranked_labels, ranked_weights)
    if positives == 0:
        return np.nan
    count = math.ceil(TOP_FRACTION * ranked_weights.sum())
    preceding = ranked_weights.cumsum() - ranked_weights
    selected = np.clip(count - preceding, 0, ranked_weights)
    return np.dot(ranked_labels, selected) / positives


def calculate_metrics(name, data, method):
    labels = data["NoShow"].to_numpy(dtype=int)
    scores = data[method].to_numpy()
    threshold = 4 if method == "Traditional" else HIGH_THRESHOLD
    decisions = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, decisions, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
    order = ranked_order(data, method)
    return {
        "split": name, "method": method, "records": len(data), "no_shows": labels.sum(),
        "roc_auc": roc_auc_score(labels, scores) if np.unique(labels).size == 2 else np.nan,
        "recall_top_20": recall_top_20(labels[order], np.ones(len(data), dtype=int)),
        "accuracy": accuracy_score(labels, decisions), "precision": precision,
        "recall": recall, "f1": f1, "pr_auc_ap": average_precision_score(labels, scores),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def bootstrap(name, data, replicates):
    labels = data["NoShow"].to_numpy(dtype=int)
    clusters, patient_index = np.unique(data["PatientId"].to_numpy(), return_inverse=True)
    scores = {method: data[method].to_numpy() for method in METHODS}
    orders = {method: ranked_order(data, method) for method in METHODS}
    resampled = {method: {"roc_auc": [], "recall_top_20": []} for method in METHODS}
    rng = np.random.default_rng(SEED)
    for _ in range(replicates):
        draws = rng.integers(len(clusters), size=len(clusters))
        weights = np.bincount(draws, minlength=len(clusters))[patient_index]
        positives = weights @ labels
        for method in METHODS:
            order = orders[method]
            if 0 < positives < weights.sum():
                resampled[method]["roc_auc"].append(
                    roc_auc_score(labels, scores[method], sample_weight=weights)
                )
            if positives:
                resampled[method]["recall_top_20"].append(
                    recall_top_20(labels[order], weights[order])
                )

    rows = []
    for method, measurements in resampled.items():
        for metric, values in measurements.items():
            low, high = np.percentile(values, [2.5, 97.5]) if values else (np.nan, np.nan)
            rows.append({
                "split": name, "method": method, "metric": metric,
                "ci_95_low": low, "ci_95_high": high, "valid_replicates": len(values),
                "requested_replicates": replicates, "patients": len(clusters),
            })
    return rows


def subgroups(name, data):
    rows = []
    for label, field, low, high in GROUPS:
        subset = data.loc[data[field].between(low, high)]
        labels = subset["NoShow"].to_numpy(dtype=int)
        positives = labels.sum()
        for method in METHODS:
            order = ranked_order(subset, method)
            rows.append({
                "split": name, "group": label, "method": method, "records": len(subset),
                "no_shows": positives,
                "small_group": len(subset) < 100 or min(positives, len(subset) - positives) < 20,
                "roc_auc": (
                    roc_auc_score(labels, subset[method]) if 0 < positives < len(subset)
                    else np.nan
                ),
                "recall_top_20": recall_top_20(labels[order], np.ones(len(subset), dtype=int)),
            })
    return rows


def peak_rss_mb():
    if sys.platform == "win32":
        from ctypes import wintypes

        class ProcessMemory(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD), ("page_faults", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t),
                ("other_counters", ctypes.c_size_t * 7),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        memory = ProcessMemory()
        memory.size = ctypes.sizeof(memory)
        get_memory = kernel.K32GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(memory), memory.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return memory.peak_working_set / 1_000_000

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1 if sys.platform == "darwin" else 1024) / 1_000_000


class BenchmarkAdapter(MLScorerAdapter):
    def __init__(self, model):
        self.model = model
        self.features = FEATURES
        self.model_version = "1.0"


def benchmark_worker(method, inputs_file, model_file):
    inputs = joblib.load(inputs_file)
    scorer = calculate_rule_risk
    if method == "AI":
        scorer = BenchmarkAdapter(joblib.load(model_file)).predict

    with threadpool_limits(limits=1):
        for appointment in inputs[:32]:
            scorer(appointment)
        measurements = []
        for _ in range(5):
            times = []
            for appointment in inputs:
                start = time.perf_counter_ns()
                scorer(appointment)
                times.append((time.perf_counter_ns() - start) / 1_000_000)
            measurements.append(times)

    return {"measurements": measurements, "peak_process_rss_mb": peak_rss_mb()}


def benchmark(final_test, model):
    inputs = (
        final_test.sort_values("AppointmentID")
        .sample(n=256, random_state=SEED)[list(LATENCY_FIELDS)]
        .to_dict("records")
    )
    summary, runs = [], []
    with tempfile.TemporaryDirectory(prefix="attendwise-bench-") as directory:
        inputs_file = Path(directory) / "inputs.joblib"
        model_file = Path(directory) / "model.joblib"
        joblib.dump(inputs, inputs_file)
        joblib.dump(model, model_file)
        for method in METHODS:
            output = subprocess.check_output(
                [
                    sys.executable, "-m", "evaluation.evaluate", "--benchmark-worker",
                    method, str(inputs_file), str(model_file),
                ],
                cwd=ROOT, text=True, encoding="utf-8",
            )
            result = json.loads(output)
            measurements = np.asarray(result["measurements"])
            run_means = measurements.mean(axis=1)
            for index, times in enumerate(measurements, start=1):
                runs.append({
                    "method": method, "run": index, "records": len(times),
                    "median_ms": np.median(times), "p95_ms": np.percentile(times, 95),
                    "mean_ms": times.mean(),
                })
            summary.append({
                "method": method, "runs": len(measurements), "records_per_run": len(inputs),
                "median_ms": np.median(measurements), "p95_ms": np.percentile(measurements, 95),
                "mean_ms": measurements.mean(), "mean_of_run_means_ms": run_means.mean(),
                "sd_of_run_means_ms": run_means.std(ddof=1),
                "peak_process_rss_mb": result["peak_process_rss_mb"],
            })
    return summary, runs


def make_charts(output, metrics, groups, latency):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#366386", "#d27535"]
    for metric, title in [("roc_auc", "ROC-AUC"), ("recall_top_20", "Recall at top 20%")]:
        values = metrics.pivot(index="split", columns="method", values=metric)
        values = values.loc[["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Pooled", "Final holdout"],
                            list(METHODS)]
        ax = values.plot.bar(figsize=(9, 4), color=colors, rot=0)
        ax.set(title=title, xlabel="", ylabel=title, ylim=(0, 1))
        ax.figure.tight_layout()
        ax.figure.savefig(output / f"{metric}.png", dpi=160)
        plt.close(ax.figure)

    values = latency.set_index("method")[["median_ms", "p95_ms", "mean_ms"]].T
    values.index = ["Median", "95th percentile", "Mean"]
    ax = values.plot.bar(figsize=(7, 4), color=colors, rot=0, logy=True)
    ax.set(title="Single-record inference latency", ylabel="Milliseconds (log scale)")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "latency.png", dpi=160)
    plt.close(ax.figure)

    pooled = groups.loc[groups["split"] == "Pooled"]
    labels = [label for label, *_ in GROUPS]
    support = pooled.drop_duplicates("group").set_index("group")["records"]
    display_labels = [f"{label} (n={support[label]:,})" for label in labels]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, metric, title in zip(axes, ("roc_auc", "recall_top_20"), ("ROC-AUC", "Recall at top 20%")):
        values = pooled.pivot(index="group", columns="method", values=metric).loc[labels, list(METHODS)]
        values.index = display_labels
        values.iloc[::-1].plot.barh(ax=ax, color=colors)
        ax.set(title=title, ylabel="", xlim=(0, 1))
    fig.suptitle("Walk-forward subgroup performance")
    fig.tight_layout()
    fig.savefig(output / "common_vs_rare.png", dpi=160)
    plt.close(fig)


def print_table(title, table):
    print(f"\n{title}", flush=True)
    print(table.to_string(index=False, na_rep="Undefined", float_format=lambda v: f"{v:.6f}"),
          flush=True)


def evaluate(args):
    data = prepare_features(public_csv() if args.download else args.dataset)
    folds, final = partition(data)
    print(f"Frozen configuration: {MODEL_PARAMS}; AI HIGH >= {HIGH_THRESHOLD}; "
          "Traditional HIGH >= 4; rank by descending score then ascending appointment ID.",
          flush=True)
    print(f"Verified {EXPECTED_POOLED:,} pooled IDs, {EXPECTED_HOLDOUT:,} holdout IDs, "
          "and zero overlap. Hybrid: not evaluated.", flush=True)
    print(f"Environment: Python {platform.python_version()}, {platform.platform()}, "
          "one numerical-library thread per process.", flush=True)

    scored_folds, training_rows = [], []
    with threadpool_limits(limits=1):
        for name, train, test in folds:
            print(f"Fitting {name}: {len(train):,} train / {len(test):,} evaluation", flush=True)
            scored, _, training = train_and_score(name, train, test)
            scored_folds.append((name, scored))
            training_rows.append(training)
        pooled = pd.concat([scored for _, scored in scored_folds], ignore_index=True)

        name, train, test = final
        print(f"Fitting {name}: {len(train):,} train / {len(test):,} evaluation", flush=True)
        holdout, final_model, training = train_and_score(name, train, test)
        training_rows.append(training)

        if args.error_analysis:
            from evaluation.error_analysis import export_error_analysis

            export_error_analysis(scored_folds, holdout, GROUPS, args.output)
            return

        evaluation_sets = [*scored_folds, ("Pooled", pooled), (name, holdout)]
        metrics, intervals = [], []
        for name, scored in evaluation_sets:
            metrics.extend(calculate_metrics(name, scored, method) for method in METHODS)
            print(f"Patient bootstrap: {name} ({args.bootstrap:,} replicates)", flush=True)
            intervals.extend(bootstrap(name, scored, args.bootstrap))
        groups = [*subgroups("Pooled", pooled), *subgroups("Final holdout", holdout)]

    _, _, final_test = final
    latency, latency_runs = benchmark(final_test, final_model)
    deployment = ROOT / "models" / "attendwise_model.pkl"
    sizes = [
        {"model": "Deployed AI artifact", "bytes": deployment.stat().st_size},
        {"model": "Evaluation holdout AI artifact (serialized in memory)",
         "bytes": training_rows[-1]["evaluation_model_bytes"]},
        {"model": "Traditional (no model artifact)", "bytes": None},
    ]
    tables = {
        "metrics": pd.DataFrame(metrics), "confidence_intervals": pd.DataFrame(intervals),
        "subgroups": pd.DataFrame(groups), "training": pd.DataFrame(training_rows),
        "latency": pd.DataFrame(latency), "latency_runs": pd.DataFrame(latency_runs),
        "model_sizes": pd.DataFrame(sizes),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for key, table in tables.items():
        table.to_csv(args.output / f"{key}.csv", index=False)
        print_table(key.replace("_", " ").title(), table)
    make_charts(args.output, tables["metrics"], tables["subgroups"], tables["latency"])
    print(f"\nResults and charts: {args.output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--dataset", type=Path, default=ROOT / "data" / "KaggleV2-May-2016.csv")
    data.add_argument("--download", action="store_true", help="Read the public Kaggle CSV in memory.")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "results")
    parser.add_argument("--bootstrap", type=int, default=500, help="Patient bootstrap replicates.")
    parser.add_argument(
        "--error-analysis", action="store_true",
        help="Reproduce the same predictions and export anonymized errors without benchmarking.",
    )
    parser.add_argument("--benchmark-worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.benchmark_worker:
        print(json.dumps(benchmark_worker(*args.benchmark_worker)))
        return
    if args.bootstrap < 1:
        parser.error("--bootstrap must be a positive integer.")
    if not args.download and not args.dataset.is_file():
        parser.error(f"Dataset file missing: {args.dataset}. Pass --dataset or --download.")
    evaluate(args)


if __name__ == "__main__":
    main()
