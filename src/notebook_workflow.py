"""Execution entry points shared by the notebooks and terminal."""
from hashlib import sha256
import json

from .paths import CLEAN, META, RAW, REPORTS


def run(stage, *, display_charts=True):
    if stage not in range(1, 10):
        raise ValueError("Notebook stage must be 1 through 9")
    import pandas as pd

    if stage == 1:
        if not RAW.exists():
            from .data_collection import collect, session
            with session() as client:
                collect(client, 20000)
        metadata = json.loads(META.read_text())
        verification_path = REPORTS / "snapshot_verification.json"
        previous = json.loads(verification_path.read_text()) if verification_path.exists() else {}
        expected_digest = metadata.get("raw_sha256")
        if not expected_digest and previous.get("collected_at_utc") == metadata.get("collected_at_utc"):
            expected_digest = previous.get("sha256")
        digest = sha256(RAW.read_bytes()).hexdigest()
        if expected_digest and digest != expected_digest:
            raise ValueError("Raw CSV hash does not match the recorded snapshot; restore the original file")
        raw = pd.read_csv(RAW, dtype={":id": "string", "dol_vehicle_id": "string"}, low_memory=False)
        expected = {":id", *metadata["schema"]}
        dates = pd.to_datetime(raw["date_of_vehicle_sale"], errors="raise")
        prices = pd.to_numeric(raw["sale_price"], errors="raise")
        if (metadata["status"] != "collected" or len(raw) != metadata["collected_rows"]
                or set(raw) != expected or not raw[":id"].is_unique or raw[":id"].isna().any()
                or not prices.between(0, float("inf"), inclusive="neither").all()
                or dates.isna().any() or not dates.is_monotonic_decreasing
                or not raw["transaction_type"].isin(metadata["selected_title_labels"]).all()
                or not raw["new_or_used_vehicle"].str.upper().eq("USED").all()
                or not raw["electric_vehicle_type"].str.contains(
                    "Battery Electric|Plug-in Hybrid", case=False, na=False
                ).all()):
            raise ValueError("CSV does not match the collected snapshot or eligibility rules")
        verification = {
            "source": metadata["source"], "license": metadata["license"],
            "collected_at_utc": metadata["collected_at_utc"],
            "dataset_rows": metadata["dataset_rows"], "matching_title_rows": metadata["matching_title_rows"],
            "raw_rows": len(raw), "raw_columns": len(raw.columns),
            "earliest_sale": str(dates.min().date()), "latest_sale": str(dates.max().date()),
            "sha256": digest,
            "title_counts": raw["transaction_type"].value_counts().to_dict(),
            "powertrain_counts": raw["electric_vehicle_type"].value_counts().to_dict(),
        }
        verification_path.write_text(json.dumps(verification, indent=2))
        print(json.dumps(verification, indent=2))
        return
    if not RAW.exists():
        raise FileNotFoundError("Run stage 1 of the notebook to collect or verify the data")
    if stage == 2:
        frame = pd.read_csv(RAW, dtype={":id": "string", "dol_vehicle_id": "string"}, low_memory=False)
        print("Shape:", frame.shape)
        profile = pd.DataFrame({"dtype": frame.dtypes, "missing": frame.isna().sum(),
                                "unique": frame.nunique()})
        print(profile.to_string())
        profile.to_csv(REPORTS / "data_profile.csv", index_label="field")
        measurements = ["sale_price", "model_year", "odometer_reading", "electric_range"]
        statistics = frame[measurements].describe(percentiles=[.01, .05, .25, .50, .75, .95, .99]).T
        statistics.to_csv(REPORTS / "descriptive_statistics.csv", index_label="feature")
        print(statistics.to_string())
        sale = pd.to_datetime(frame["date_of_vehicle_sale"])
        filed = pd.to_datetime(frame["transaction_date"])
        print("Days from sale to title transaction")
        print((filed - sale).dt.days.describe().to_string())
    elif stage == 3:
        from .data_cleaning import main
        main()
    else:
        from .preprocessing import FEATURES, load_cleaned
        frame = load_cleaned(CLEAN)
        if stage == 4:
            print(frame[FEATURES].dtypes)
            print(frame[FEATURES].isna().mean().rename("missing fraction"))
        elif stage == 5:
            from .visualization import eda
            findings = eda(frame)
            (REPORTS / "eda_findings.json").write_text(json.dumps(findings, indent=2))
            if display_charts:
                show(findings)
        elif stage == 6:
            print(frame[["vehicle_age", "miles_per_year", "sale_year", "sale_month"]].describe())
        elif stage == 7:
            from .train import fit
            print(fit().to_string(index=False))
        elif stage == 8:
            from .evaluate import evaluate
            from .visualization import comparison
            print(json.dumps(evaluate(), indent=2))
            comparison()
            if display_charts:
                show([("model_comparison", "Compare training, validation, and forward CV MAE. A wider gap can indicate overfitting or temporal drift.")])
        elif stage == 9:
            from .visualization import interpret
            results = interpret()
            (REPORTS / "interpretation.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(results, indent=2))
            if display_charts:
                show([
                    ("actual_predicted", "The diagonal marks perfect predictions. Distance from it is prediction error."),
                    ("residuals", "Positive residuals indicate underestimation. Inspect the center and tails."),
                    ("residual_vs_predicted", "Inspect whether the spread and sign of errors change as predicted price rises."),
                    ("subgroup_mae", "Manufacturer MAE mixes price tiers, vehicle conditions, and differing sample sizes."),
                    ("permutation_importance", "A positive value indicates sensitivity to shuffling the input. Similar predictors may share signal."),
                ])
            for name in ("test_subgroups", "largest_errors"):
                print(pd.read_csv(REPORTS / f"{name}.csv").to_string(index=False))


def show(figures):
    from IPython.display import Image, display
    from .paths import FIGURES
    for key, interpretation in figures:
        if not (FIGURES / f"{key}.png").exists():
            continue
        print(interpretation)
        display(Image(filename=FIGURES / f"{key}.png"))



def main():
    """Build the empirical outputs without downloading or needing a notebook kernel."""
    if not RAW.is_file() or not META.is_file():
        raise SystemExit("Missing raw CSV or metadata. Restore the pair, or explicitly run python -m src.data_collection.")
    for stage in range(1, 10):
        print(f"Stage {stage}/9", flush=True)
        run(stage, display_charts=False)
    from .reporting import generate
    generate()


if __name__ == "__main__":
    main()
