from pathlib import Path

import joblib
import pandas as pd
from features import FEATURES, prepare_features
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

BASE_DIR = Path(__file__).resolve().parents[1]

# Prepare dataset
df = prepare_features()

# Chronological dataset split
train_end = pd.Timestamp("2016-05-18", tz="UTC")
validation_end = pd.Timestamp("2016-05-25", tz="UTC")

train = df[df["AppointmentDay"] < train_end]

validation = df[
    (df["BookingDate"] >= train_end) & (df["AppointmentDay"] < validation_end)
]

test = df[df["BookingDate"] >= validation_end]

X_train = train[FEATURES]
y_train = train["NoShow"]

X_val = validation[FEATURES]
y_val = validation["NoShow"]

print("Training records:", len(train))
print("Validation records:", len(validation))
print("Reserved testing records:", len(test))

# Create the AI model
model = HistGradientBoostingClassifier(
    max_iter=100, learning_rate=0.1, max_depth=5, random_state=42
)

# Train the model
print("\nTraining AI model...")
model.fit(X_train, y_train)

# Validate the model
predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)[:, 1]

print("\nVALIDATION RESULTS")
print("-" * 35)

print("Accuracy:", round(accuracy_score(y_val, predictions), 4))

print("ROC-AUC:", round(roc_auc_score(y_val, probabilities), 4))

print("F1 Score:", round(f1_score(y_val, predictions, zero_division=0), 4))

# Save trained model
model_path = BASE_DIR / "models/attendwise_model.pkl"
model_path.parent.mkdir(exist_ok=True)

joblib.dump({"model": model, "features": FEATURES, "model_version": "1.0"}, model_path)

print("\nModel trained successfully.")
print("Model saved at:", model_path)
