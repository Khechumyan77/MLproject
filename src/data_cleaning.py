"""Audit sale eligibility, measurement quality, and duplicated sale records."""
import json

import numpy as np
import pandas as pd

from .data_collection import REQUIRED
from .feature_engineering import category, engineer
from .paths import CLEAN, META, RAW, REPORTS


def clean(raw, title_types):
    missing = REQUIRED - set(raw)
    if missing:
        raise ValueError(f"Missing required source fields: {sorted(missing)}")
    frame = raw.copy()
    audit = {"raw_rows": len(frame), "raw_columns": len(frame.columns)}

    def retain(label, mask):
        nonlocal frame
        kept = frame.loc[mask.fillna(False)].copy()
        audit[label] = len(frame) - len(kept)
        frame = kept

    for name in ("make", "model", "new_or_used_vehicle", "transaction_type",
                 "electric_vehicle_type", "county", "state", "odometer_code"):
        if name in frame:
            frame[name] = category(frame[name])
    ev = frame["electric_vehicle_type"]
    frame["electric_vehicle_type"] = np.select(
        [ev.str.contains("BATTERY ELECTRIC", na=False), ev.str.contains("PLUG-IN HYBRID", na=False)],
        ["BEV", "PHEV"], default="")
    for name in ("sale_price", "model_year", "odometer_reading", "electric_range"):
        frame[name] = pd.to_numeric(frame.get(name, np.nan), errors="coerce")
    frame["date_of_vehicle_sale"] = pd.to_datetime(
        frame["date_of_vehicle_sale"], errors="coerce", format="mixed", utc=True
    ).dt.tz_convert(None).dt.normalize()
    retain("ineligible_transaction", frame["new_or_used_vehicle"].eq("USED")
           & frame["transaction_type"].isin([label.upper() for label in title_types])
           & frame["electric_vehicle_type"].isin(["BEV", "PHEV"]))
    retain("invalid_or_unreported_price", np.isfinite(frame["sale_price"]) & frame["sale_price"].gt(0))
    retain("invalid_sale_date", frame["date_of_vehicle_sale"].between(
        pd.Timestamp("1990-01-01"), pd.Timestamp.today().normalize()))
    year = frame["model_year"]
    retain("invalid_model_year", year.between(1990, frame["date_of_vehicle_sale"].dt.year + 1)
           & year.mod(1).eq(0))
    key = ["dol_vehicle_id", "date_of_vehicle_sale", "sale_price"]
    retain("duplicate_snapshot_rows", ~frame.duplicated(subset=frame.columns.difference([":id"])))
    retain("repeated_identified_sale", ~(
        frame["dol_vehicle_id"].notna() & frame.duplicated(subset=key)
    ))
    odometer = frame["odometer_reading"]
    invalid = odometer.notna() & ~odometer.between(0, 1_000_000)
    if "odometer_code" in frame:
        invalid |= odometer.notna() & frame["odometer_code"].str.contains(
            "NOT ACTUAL|EXCEED|EXEMPT|UNKNOWN", na=False)
    audit["odometer_values_set_missing"] = int(invalid.sum())
    frame.loc[invalid, "odometer_reading"] = np.nan
    ranges = frame["electric_range"]
    invalid_range = ranges.notna() & (~np.isfinite(ranges) | ranges.le(0))
    audit["electric_range_values_set_missing"] = int(invalid_range.sum())
    frame.loc[invalid_range, "electric_range"] = np.nan
    audit["prices_under_500_retained"] = int(frame["sale_price"].lt(500).sum())
    audit["prices_over_150000_retained"] = int(frame["sale_price"].gt(150000).sum())
    audit["clean_rows"] = len(frame)
    audit["missing_vehicle_ids"] = int(frame["dol_vehicle_id"].isna().sum())
    frame["transaction_date"] = pd.to_datetime(
        frame["transaction_date"], errors="coerce", format="mixed", utc=True,
    ).dt.tz_convert(None).dt.normalize()
    frame["state"] = category(frame.get("state_of_residence", pd.Series(pd.NA, index=frame.index)))
    fields = ["make", "model", "model_year", "electric_vehicle_type", "odometer_reading",
              "electric_range", "county", "state", "date_of_vehicle_sale", "sale_price",
              "dol_vehicle_id", "transaction_date"]
    return engineer(frame.reindex(columns=fields)), audit


def main():
    metadata = json.loads(META.read_text())
    raw = pd.read_csv(RAW, dtype={"dol_vehicle_id": "string"})
    frame, audit = clean(raw, metadata["selected_title_labels"])
    if frame.empty:
        raise ValueError("Cleaning left no eligible sale records")
    frame.to_csv(CLEAN, index=False)
    (REPORTS / "cleaning_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
