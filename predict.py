"""Estimate a Washington used plug-in vehicle sale price."""
import argparse
from datetime import date
import math

from src.paths import MODEL


def parse_vehicle(make, model, powertrain, year, odometer, sale_date):
    make, model = (" ".join(value.upper().split()) for value in (make, model))
    powertrain = powertrain.strip().upper()
    if not make or not model:
        raise ValueError("Make and model are required")
    if powertrain not in {"BEV", "PHEV"}:
        raise ValueError("Powertrain must be BEV or PHEV")
    given_date = sale_date.strip()
    sale_date = date.fromisoformat(given_date)
    if given_date != sale_date.isoformat():
        raise ValueError("Sale date must be in YYYY-MM-DD format")
    year = int(year)
    if not 1990 <= sale_date.year <= 2100 or not 1990 <= year <= sale_date.year + 1:
        raise ValueError("Check sale date (1990–2100) and model year")
    miles = float(odometer) if str(odometer).strip() else math.nan
    if str(odometer).strip() and not 0 <= miles <= 1_000_000:
        raise ValueError("Mileage must be between 0 and 1,000,000 miles")
    return {"make": make, "model": model, "electric_vehicle_type": powertrain,
            "model_year": year, "odometer_reading": miles, "date_of_vehicle_sale": sale_date.isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle", nargs=6, metavar="VALUE",
                        help="Make, model, BEV/PHEV, model year, miles (or empty), sale date")
    args = parser.parse_args()
    if not MODEL.exists():
        parser.exit(1, "No trained model. Collect and clean the real data, then run python -m src.train.\n")
    try:
        values = args.vehicle or [
            input("Make: "), input("Model: "), input("BEV or PHEV: "),
            input("Model year: "), input("Odometer miles (blank if unknown): "),
            input("Expected sale date (YYYY-MM-DD): "),
        ]
        row = parse_vehicle(*values)
    except KeyboardInterrupt:
        parser.exit(130, "\nPrediction cancelled.\n")
    except EOFError:
        parser.error("Incomplete input. Supply all six values or pass --vehicle.")
    except ValueError as error:
        parser.error(str(error))
    import joblib
    import pandas as pd
    from src.feature_engineering import engineer
    from src.preprocessing import FEATURES
    pipeline = joblib.load(MODEL)
    prediction = pipeline.predict(engineer(pd.DataFrame([row]))[FEATURES])[0]
    if not math.isfinite(prediction) or prediction < 0:
        parser.exit(1, "The model returned an invalid estimate for these inputs.\n")
    print(f"Estimated sale price: ${prediction:,.2f} USD")
    print("This estimate is not a guaranteed market price.")


if __name__ == "__main__":
    main()
