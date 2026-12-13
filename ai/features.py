import pandas as pd

if __package__:
    from .preprocess import load_data
else:
    from preprocess import load_data


def prepare_features(dataset_path=None):
    df = load_data() if dataset_path is None else load_data(dataset_path)

    df["VisitDate"] = df["AppointmentDay"].dt.normalize()
    df["BookingDate"] = df["ScheduledDay"].dt.normalize()

    # Calculate daily patient attendance history
    history = df.groupby(["PatientId", "VisitDate"], as_index=False).agg(
        PriorAppointments=("NoShow", "size"), PriorNoShows=("NoShow", "sum")
    )

    history = history.sort_values("VisitDate")

    history["PriorAppointments"] = history.groupby("PatientId")[
        "PriorAppointments"
    ].cumsum()

    history["PriorNoShows"] = history.groupby("PatientId")["PriorNoShows"].cumsum()

    # Use only history available before booking
    df = pd.merge_asof(
        df.sort_values("BookingDate"),
        history.sort_values("VisitDate"),
        left_on="BookingDate",
        right_on="VisitDate",
        by="PatientId",
        direction="backward",
        allow_exact_matches=False,
    )

    df["PriorAppointments"] = df["PriorAppointments"].fillna(0)
    df["PriorNoShows"] = df["PriorNoShows"].fillna(0)

    df["PriorNoShowRate"] = df["PriorNoShows"] / df["PriorAppointments"].clip(lower=1)

    # Represent age using decade-based age bands
    df["AgeBand"] = df["Age"] // 10

    return df


FEATURES = [
    "AgeBand",
    "LeadDays",
    "Weekday",
    "BookingHour",
    "PriorAppointments",
    "PriorNoShows",
    "PriorNoShowRate",
]


if __name__ == "__main__":
    df = prepare_features()

    print(df[FEATURES].head(10))
    print("\nTotal records:", len(df))
    print("Feature preparation completed.")
