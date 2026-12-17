import math
import unittest

from predict import parse_vehicle


class PredictionValidationTests(unittest.TestCase):
    def test_strip_and_normalize(self):
        values = parse_vehicle(" tesla ", "model   3", "bev", "2020", "35700", "2025-10-01")
        self.assertEqual(values["make"], "TESLA")
        self.assertEqual(values["model"], "MODEL 3")
        self.assertEqual(values["odometer_reading"], 35700)

    def test_unknown_mileage(self):
        values = parse_vehicle("Example", "Prototype", "PHEV", "2020", "", "2025-10-01")
        self.assertTrue(math.isnan(values["odometer_reading"]))

    def test_invalid_inputs(self):
        for powertrain, year, mileage in [("ICE", "2020", "10"), ("BEV", "2030", "10"),
                                          ("BEV", "2020", "-1"), ("BEV", "2020", "nan")]:
            with self.subTest(powertrain=powertrain, year=year, mileage=mileage):
                with self.assertRaises(ValueError):
                    parse_vehicle("Example", "Prototype", powertrain, year, mileage, "2025-10-01")


def test_invalid_far_future_and_compact_dates():
    import pytest

    for day in ("9999-01-01", "20261015"):
        with pytest.raises(ValueError):
            parse_vehicle("Tesla", "Model 3", "BEV", "2021", "43000", day)


def test_interactive_interrupt_is_clean(monkeypatch, capsys, tmp_path):
    import pytest
    from unittest.mock import Mock
    import predict

    artifact = tmp_path / "unused.joblib"
    artifact.touch()
    monkeypatch.setattr(predict, "MODEL", artifact)
    monkeypatch.setattr("sys.argv", ["predict.py"])
    monkeypatch.setattr("builtins.input", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(SystemExit) as error:
        predict.main()
    assert error.value.code == 130
    assert "Prediction cancelled" in capsys.readouterr().err
