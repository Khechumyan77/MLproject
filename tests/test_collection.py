"""Exercise transport and schema checks without calling the API."""
import unittest
from unittest.mock import Mock, patch

from src.data_collection import API, REQUIRED, get, inspect, session


class CollectionTests(unittest.TestCase):
    def test_http_errors_are_raised_before_json(self):
        client = Mock()
        client.get.return_value.raise_for_status.side_effect = ValueError("HTTP failure")
        with self.assertRaisesRegex(ValueError, "HTTP failure"):
            get(client, API, **{"$limit": 1})
        client.get.assert_called_once_with(API, params={"$limit": 1}, timeout=(8, 45))
        client.get.return_value.json.assert_not_called()

    def test_missing_schema_columns_are_reported(self):
        with patch("src.data_collection.get", return_value={"columns": []}):
            with self.assertRaisesRegex(ValueError, "sale_price"):
                inspect(Mock())

    def test_count_and_group_responses_are_separate(self):
        schema = [{"fieldName": name, "dataTypeName": "text"} for name in REQUIRED]
        with patch("src.data_collection.get", side_effect=[
            {"columns": schema}, [{"sale_price": "1"}], [{"n": "100"}],
            [{"transaction_type": "Transfer Title", "n": "30"}],
        ]):
            info = inspect(Mock())
        self.assertEqual(info["dataset_rows"], 100)
        self.assertEqual(info["sample_field_names"], ["sale_price"])
        self.assertEqual(info["candidate_groups"][0]["n"], "30")

    def test_retries_are_bounded_and_respect_rate_limits(self):
        with session() as client:
            retry = client.get_adapter(API).max_retries
        self.assertEqual(retry.total, 3)
        self.assertIn(429, retry.status_forcelist)
        self.assertTrue(retry.respect_retry_after_header)
