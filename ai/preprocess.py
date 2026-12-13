from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]


def load_data(dataset_path=BASE_DIR / "data/KaggleV2-May-2016.csv"):
    df = pd.read_csv(dataset_path)

    print("Original dataset shape:", df.shape)

    # Convert columns into dates
    df["ScheduledDay"] = pd.to_datetime(df["ScheduledDay"], utc=True)
    df["AppointmentDay"] = pd.to_datetime(df["AppointmentDay"], utc=True)

    # Calculate days between booking and appointment
    df["LeadDays"] = (
        df["AppointmentDay"].dt.normalize() - df["ScheduledDay"].dt.normalize()
    ).dt.days

    # Remove invalid records
    df = df[df["Age"] >= 0]
    df = df[df["LeadDays"] >= 0].copy()

    # Convert Yes/No into numbers
    df["NoShow"] = df["No-show"].map({"Yes": 1, "No": 0})

    # Extract useful features
    df["Weekday"] = df["AppointmentDay"].dt.dayofweek
    df["BookingHour"] = df["ScheduledDay"].dt.hour

    # Convert handicap into a binary value
    df["Handcap"] = (df["Handcap"] > 0).astype(int)

    return df


if __name__ == "__main__":
    df = load_data()

    print("\nCleaned dataset shape:", df.shape)
    print("\nMissing values:", df.isnull().sum().sum())
    print("\nAttendance distribution:")
    print(df["NoShow"].value_counts())

    print("\nNo-show percentage:")
    print(round(df["NoShow"].mean() * 100, 2), "%")

    print("\nData preprocessing completed successfully.")
