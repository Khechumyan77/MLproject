"""Chronological and vehicle-disjoint evaluation."""
import numpy as np
import pandas as pd

NUMERIC = ["model_year", "vehicle_age", "odometer_reading", "miles_per_year"]
CATEGORICAL = ["make", "model", "electric_vehicle_type"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "sale_price"


def preprocessor(scale):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = [SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True)]
    if scale:
        numeric.append(StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="UNKNOWN"),
        OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False),
    )
    return ColumnTransformer([("numeric", make_pipeline(*numeric), NUMERIC),
                              ("categorical", categorical, CATEGORICAL)])


def purge(earlier, later):
    return earlier.loc[~earlier["dol_vehicle_id"].isin(later["dol_vehicle_id"].dropna())]


def recorded_before(frame, cutoff):
    """Approximate label availability using the administrative transaction date."""
    if "transaction_date" not in frame:
        return frame
    filed = frame["transaction_date"]
    return frame.loc[filed.ge(frame["date_of_vehicle_sale"]) & filed.lt(cutoff)]


def split_with_audit(frame):
    """Return date-ordered groups and mutually exclusive exclusion counts."""
    if frame["date_of_vehicle_sale"].isna().any():
        raise ValueError("Eligible sales must have a valid sale date")
    frame = frame.sort_values("date_of_vehicle_sale", kind="stable").reset_index(drop=True)
    dates = frame["date_of_vehicle_sale"]
    if len(frame) < 40:
        raise ValueError("At least 40 eligible records are needed for temporal evaluation")
    first, second = dates.iloc[int(len(frame) * .70)], dates.iloc[int(len(frame) * .85)]
    train_at_boundary = frame[dates.lt(first)]
    val_at_boundary = frame[dates.ge(first) & dates.lt(second)]
    test = frame[dates.ge(second)]
    after_purge = (
        purge(purge(train_at_boundary, val_at_boundary), test),
        purge(val_at_boundary, test),
        test,
    )
    parts = (recorded_before(after_purge[0], first),
             recorded_before(after_purge[1], second), test)
    if min(map(len, parts)) < 5:
        raise ValueError("Insufficient distinct sale dates or vehicles after splitting")
    audit = {"eligible_rows": len(frame), "retained_rows": sum(map(len, parts)),
             "excluded_rows": len(frame) - sum(map(len, parts)), "partitions": {}}
    for name, initial, purged, kept, cutoff in zip(
        ("train", "validation", "test"), (train_at_boundary, val_at_boundary, test),
        after_purge, parts, (first, second, None),
    ):
        missing = invalid = late = 0
        if cutoff is not None and "transaction_date" in purged:
            filed = purged["transaction_date"]
            missing = int(filed.isna().sum())
            invalid = int(filed.lt(purged["date_of_vehicle_sale"]).sum())
            late = int(filed.ge(cutoff).sum())
        audit["partitions"][name] = {
            "date_window_rows": len(initial), "vehicle_overlap_exclusions": len(initial) - len(purged),
            "missing_filing_date_exclusions": missing, "pre_sale_filing_exclusions": invalid,
            "late_filing_exclusions": late, "kept_rows": len(kept),
            "filing_cutoff_exclusive": cutoff.date().isoformat() if cutoff is not None else None,
        }
    return parts, audit


def split(frame):
    return split_with_audit(frame)[0]


def temporal_cv(frame, folds=3):
    dates = frame["date_of_vehicle_sale"]
    blocks = np.array_split(np.sort(dates.unique()), folds + 1)
    if any(len(block) == 0 for block in blocks):
        raise ValueError("Insufficient unique training sale dates for cross-validation")
    for block in blocks[1:]:
        valid = frame.loc[dates.isin(block)]
        train = purge(frame.loc[dates.lt(block[0])], valid)
        train = recorded_before(train, block[0])
        if min(len(train), len(valid)) < 2:
            raise ValueError("A temporal CV fold has insufficient rows after vehicle purging")
        yield frame.index.get_indexer(train.index), frame.index.get_indexer(valid.index)


def load_cleaned(path):
    frame = pd.read_csv(path, dtype={"dol_vehicle_id": "string"})
    required = set(FEATURES + [TARGET, "dol_vehicle_id", "date_of_vehicle_sale", "transaction_date"])
    if missing := required - set(frame):
        raise ValueError(f"Cleaned dataset is missing required columns: {sorted(missing)}")
    for name in ("date_of_vehicle_sale", "transaction_date"):
        frame[name] = pd.to_datetime(frame[name], format="mixed", errors="raise").dt.normalize()
    if not (np.isfinite(frame[TARGET]) & frame[TARGET].gt(0)).all():
        raise ValueError("The cleaned dataset must contain only finite, positive sale prices")
    frame[CATEGORICAL] = frame[CATEGORICAL].astype(object).fillna(np.nan)
    return frame
