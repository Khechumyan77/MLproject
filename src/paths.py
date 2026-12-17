from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/vehicles_raw.csv"
META = RAW.with_name("collection_metadata.json")
CLEAN = ROOT / "data/processed/vehicles_cleaned.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODEL = ROOT / "models/best_model.joblib"
