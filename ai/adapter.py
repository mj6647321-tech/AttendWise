import time
from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]


class RiskScorer(ABC):
    @abstractmethod
    def predict(self, data):
        pass


class MLScorerAdapter(RiskScorer):
    def __init__(self):
        model_path = BASE_DIR / "models/attendwise_model.pkl"

        saved = joblib.load(model_path)

        self.model = saved["model"]
        self.features = saved["features"]
        self.model_version = saved["model_version"]

    def predict(self, data):

        start = time.perf_counter()

        features = {
            "AgeBand": data["Age"] // 10,
            "LeadDays": data["LeadDays"],
            "Weekday": data["Weekday"],
            "BookingHour": data["BookingHour"],
            "PriorAppointments": data["PriorAppointments"],
            "PriorNoShows": data["PriorNoShows"],
            "PriorNoShowRate": (
                data["PriorNoShows"] / max(data["PriorAppointments"], 1)
            ),
        }

        df = pd.DataFrame([features])
        df = df[self.features]

        probability = float(self.model.predict_proba(df)[0][1])

        latency = (time.perf_counter() - start) * 1000

        return {
            "probability": probability,
            "model_version": self.model_version,
            "latency_ms": round(latency, 2),
            "source": "AI",
        }


if __name__ == "__main__":
    sample = {
        "Age": 28,
        "LeadDays": 20,
        "Weekday": 2,
        "BookingHour": 10,
        "PriorAppointments": 5,
        "PriorNoShows": 2,
    }

    adapter = MLScorerAdapter()
    result = adapter.predict(sample)

    print("AI RISK PREDICTION")
    print("-" * 35)

    for key, value in result.items():
        print(key, ":", value)
