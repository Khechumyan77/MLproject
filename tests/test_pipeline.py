"""Minimal in-memory unit test records exercise logic without creating datasets."""
import unittest

import pandas as pd

from src.data_cleaning import clean
from src.preprocessing import FEATURES, split, temporal_cv


class PipelinePreparationTests(unittest.TestCase):
    def test_sale_cleaning_preserves_resales(self):
        sale = {"make": " Test ", "model": " Sample ", "model_year": 2020,
                "odometer_reading": 20000, "electric_range": 0, "odometer_code": "ACTUAL",
                "electric_vehicle_type": "Battery Electric Vehicle (BEV)",
                "new_or_used_vehicle": "Used", "transaction_type": "Title Transfer",
                "date_of_vehicle_sale": "2024-02-15", "transaction_date": "2024-03-01",
                "sale_price": 20000, "dol_vehicle_id": "1"}
        raw = pd.DataFrame([sale, sale, {**sale, "date_of_vehicle_sale": "2025-05-01"},
                            {**sale, "sale_price": 0}, {**sale, "transaction_type": "Renewal"},
                            {**sale, "dol_vehicle_id": "2", "odometer_reading": -10}])
        cleaned, audit = clean(raw, ["Title Transfer"])
        assert audit["clean_rows"] == 3
        assert audit["duplicate_snapshot_rows"] == 1
        assert audit["invalid_or_unreported_price"] == 1
        assert audit["ineligible_transaction"] == 1
        assert cleaned["electric_range"].isna().all()
        assert cleaned["odometer_reading"].isna().sum() == 1
        assert cleaned.iloc[0]["miles_per_year"] == 5000
        assert cleaned.iloc[0]["make"] == "TEST"


    def test_temporal_splits_and_folds_exclude_repeated_vehicles(self):
        frame = pd.DataFrame({"date_of_vehicle_sale": pd.date_range("2024-01-01", periods=100),
                              "dol_vehicle_id": [str(i) for i in range(100)]})
        frame.loc[[10, 75], "dol_vehicle_id"] = "95"
        train, validation, test = split(frame)
        assert len(train) == 69
        assert len(validation) == 14
        assert train.date_of_vehicle_sale.max() < validation.date_of_vehicle_sale.min()
        assert validation.date_of_vehicle_sale.max() < test.date_of_vehicle_sale.min()
        assert not set(train.dol_vehicle_id) & set(test.dol_vehicle_id)
        assert not set(validation.dol_vehicle_id) & set(test.dol_vehicle_id)
        for earlier, later in temporal_cv(train):
            assert train.iloc[earlier].date_of_vehicle_sale.max() < train.iloc[later].date_of_vehicle_sale.min()
            assert not set(train.iloc[earlier].dol_vehicle_id) & set(train.iloc[later].dol_vehicle_id)
        assert "sale_price" not in FEATURES
        assert "dol_vehicle_id" not in FEATURES

    def test_folds_only_train_on_transactions_recorded_before_cutoff(self):
        days = pd.date_range("2025-01-01", periods=100)
        frame = pd.DataFrame({"date_of_vehicle_sale": days, "transaction_date": days,
                              "dol_vehicle_id": [str(index) for index in range(100)]})
        frame.loc[60, "transaction_date"] = days[72]
        frame.loc[82, "transaction_date"] = days[87]
        train, valid, test = split(frame)
        assert "60" not in train.dol_vehicle_id.values
        assert "82" not in valid.dol_vehicle_id.values
        assert train.transaction_date.max() < valid.date_of_vehicle_sale.min()
        assert valid.transaction_date.max() < test.date_of_vehicle_sale.min()
        for earlier, later in temporal_cv(train):
            assert train.iloc[earlier].transaction_date.max() < train.iloc[later].date_of_vehicle_sale.min()
