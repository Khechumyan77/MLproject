"""Apply the same deterministic transformations in training and prediction."""
import numpy as np
import pandas as pd


def category(values):
    return (values.astype("string").str.strip().str.upper()
            .str.replace(r"\s+", " ", regex=True).replace("", pd.NA)
            .astype(object).where(lambda series: series.notna(), np.nan))


def engineer(frame):
    frame = frame.copy()
    dates = pd.to_datetime(frame["date_of_vehicle_sale"], errors="coerce", format="mixed")
    frame["sale_year"] = dates.dt.year
    frame["sale_month"] = dates.dt.month
    frame["vehicle_age"] = (frame["sale_year"] - frame["model_year"]).clip(lower=0)
    frame["miles_per_year"] = frame["odometer_reading"] / frame["vehicle_age"].where(
        frame["vehicle_age"].gt(0)
    )
    return frame
