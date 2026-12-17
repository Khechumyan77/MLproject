from hashlib import sha256
import json
from unittest.mock import Mock

import pandas as pd
import pytest

from src import data_collection, notebook_workflow
from src.evaluate import metrics, percentage_error_diagnostics
from src.preprocessing import load_cleaned, split_with_audit


def test_split_accounts_for_each_exclusion_once():
    days = pd.date_range("2025-01-01", periods=100)
    frame = pd.DataFrame({"date_of_vehicle_sale": days, "transaction_date": days,
                          "dol_vehicle_id": [str(i) for i in range(len(days))]})
    frame.loc[[10, 75], "dol_vehicle_id"] = "95"
    frame.loc[30, "transaction_date"] = days[29]
    frame.loc[31, "transaction_date"] = pd.NaT
    frame.loc[60, "transaction_date"] = days[70]
    frame.loc[82, "transaction_date"] = days[85]
    parts, audit = split_with_audit(frame)
    assert [len(part) for part in parts] == [66, 13, 15]
    assert audit["eligible_rows"] == audit["retained_rows"] + audit["excluded_rows"] == 100
    assert audit["excluded_rows"] == 6
    train = audit["partitions"]["train"]
    assert [train[k] for k in (
        "vehicle_overlap_exclusions", "pre_sale_filing_exclusions",
        "missing_filing_date_exclusions", "late_filing_exclusions"
    )] == [1, 1, 1, 1]
    for part in audit["partitions"].values():
        assert part["date_window_rows"] == part["kept_rows"] + sum(
            v for k, v in part.items() if k.endswith("_exclusions")
        )


def test_training_input_requires_availability_dates(tmp_path):
    path = tmp_path / "no-filing-date.csv"
    pd.DataFrame(columns=["date_of_vehicle_sale"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="transaction_date"):
        load_cleaned(path)


def test_wape_and_mape_tell_different_stories():
    scores = metrics([1, 999], [11, 989])
    assert scores["mae"] == 10
    assert scores["wape_percent"] == pytest.approx(2)
    assert scores["mape_percent"] > 500
    tail = percentage_error_diagnostics([1, 999], [11, 989])
    assert tail["low_price_rows"] == 1
    assert tail["low_price_share_of_mape_numerator_percent"] > 99
    with pytest.raises(ValueError, match="positive"):
        metrics([0, 999], [11, 989])


@pytest.mark.parametrize("cached", [False, True])
def test_snapshot_verification_rejects_changed_raw_bytes(tmp_path, monkeypatch, cached):
    raw = tmp_path / "vehicles_raw.csv"
    original = b":id,sale_price\nrow,10000\n"
    raw.write_bytes(original.replace(b"10000", b"20000"))
    digest = sha256(original).hexdigest()
    meta = tmp_path / "collection_metadata.json"
    metadata = {"collected_at_utc": "2026-12-01T12:00:00Z"}
    if cached:
        (tmp_path / "snapshot_verification.json").write_text(
            json.dumps({**metadata, "sha256": digest}))
    else:
        metadata["raw_sha256"] = digest
    meta.write_text(json.dumps(metadata))
    monkeypatch.setattr(notebook_workflow, "RAW", raw)
    monkeypatch.setattr(notebook_workflow, "META", meta)
    monkeypatch.setattr(notebook_workflow, "REPORTS", tmp_path)
    with pytest.raises(ValueError, match="Raw CSV hash"):
        notebook_workflow.run(1)


@pytest.mark.parametrize("valid", [False, True])
def test_collection_checks_cached_page_size_and_hash(tmp_path, monkeypatch, valid):
    raw = tmp_path / "vehicles_raw.csv"
    meta = tmp_path / "collection_metadata.json"
    staging = tmp_path / ".collection"
    staging.mkdir()
    rows = [{":id": "row-1", "sale_price": 10}]
    if valid:
        rows.append({":id": "row-2", "sale_price": 20})
    (staging / "page-000000000.json").write_text(json.dumps(rows))
    monkeypatch.setattr(data_collection, "RAW", raw)
    monkeypatch.setattr(data_collection, "META", meta)
    monkeypatch.setattr(data_collection, "inspect", lambda client: {
        "source_revision": [100, 200], "schema": {"sale_price": {}},
        "candidate_groups": [{"transaction_type": "Transfer Title"}],
    })

    def get(client, url, **params):
        if url == data_collection.VIEW:
            return {"rowsUpdatedAt": 100, "viewLastModified": 200}
        assert "count(*)" in params.get("$select", "")
        return [{"n": "2"}]

    monkeypatch.setattr(data_collection, "get", get)
    if valid:
        data_collection.collect(Mock(), 2)
        result = json.loads(meta.read_text())
        assert result["collected_rows"] == 2
        assert result["raw_sha256"] == sha256(raw.read_bytes()).hexdigest()
    else:
        with pytest.raises(ValueError, match="unexpected size"):
            data_collection.collect(Mock(), 2)
        assert not raw.exists() and not meta.exists()
