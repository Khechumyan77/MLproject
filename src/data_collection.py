"""Inspect the public Socrata schema and collect a resumable cohort."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .paths import META, RAW

API = "https://data.wa.gov/resource/rpr4-cgyd.json"
VIEW = "https://data.wa.gov/api/views/rpr4-cgyd.json"
PAGE = "https://data.wa.gov/Transportation/Electric-Vehicle-Title-and-Registration-Activity/rpr4-cgyd/about_data"
LICENSE = "https://opendatacommons.org/licenses/odbl/1-0/"
REQUIRED = {"sale_price", "date_of_vehicle_sale", "new_or_used_vehicle",
            "transaction_type", "electric_vehicle_type", "dol_vehicle_id",
            "make", "model", "model_year", "odometer_reading", "transaction_date"}
WHERE = (
    "upper(new_or_used_vehicle) = 'USED' AND sale_price > 0 "
    "AND date_of_vehicle_sale IS NOT NULL "
    "AND (starts_with(upper(electric_vehicle_type), 'BATTERY ELECTRIC') "
    "OR starts_with(upper(electric_vehicle_type), 'PLUG-IN HYBRID'))"
)


def session():
    client = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods={"GET"}, respect_retry_after_header=True)
    client.mount("https://", HTTPAdapter(max_retries=retry))
    if token := os.getenv("SOCRATA_APP_TOKEN"):
        client.headers["X-App-Token"] = token
    return client


def get(client, url, **params):
    response = client.get(url, params=params, timeout=(8, 45))
    response.raise_for_status()
    return response.json()


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def inspect(client):
    view = get(client, VIEW)
    columns = {col["fieldName"]: {"type": col["dataTypeName"],
                                  "description": col.get("description", "")}
               for col in view["columns"] if not col["fieldName"].startswith(":")}
    if missing := REQUIRED - columns.keys():
        raise ValueError(f"Live source schema is missing {sorted(missing)}")
    sample = get(client, API, **{"$limit": 2})
    total = get(client, API, **{"$select": "count(*) AS n"})
    groups = get(client, API, **{
        "$select": "transaction_type, count(*) AS n",
        "$where": WHERE, "$group": "transaction_type", "$order": "n DESC",
    })
    return {"source": PAGE, "api": API, "license": LICENSE,
            "publisher_license": view.get("licenseId"),
            "source_revision": [view.get("rowsUpdatedAt"), view.get("viewLastModified")],
            "schema": columns, "sample_field_names": sorted(set().union(*(row.keys() for row in sample))),
            "dataset_rows": int(total[0]["n"]), "candidate_groups": groups}


def collect(client, limit):
    if RAW.exists():
        print(f"Using existing raw snapshot at {RAW}")
        return
    staging = RAW.parent / ".collection"
    staging.mkdir(parents=True, exist_ok=True)
    with (staging / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if RAW.exists():
            return
        info = inspect(client)
        # Inspect actual categories and take ownership title records only.
        title_types = sorted(
            group["transaction_type"] for group in info["candidate_groups"]
            if "title" in (group.get("transaction_type") or "").lower()
            and any(word in group["transaction_type"].lower()
                    for word in ("transfer", "original"))
            and not any(word in group["transaction_type"].lower()
                        for word in ("duplicate", "replacement", "correction"))
        )
        if not title_types:
            raise ValueError(f"Review candidate transaction labels: {info['candidate_groups']}")
        allowed = ", ".join("'" + value.replace("'", "''") + "'" for value in title_types)
        where = WHERE + f" AND transaction_type IN ({allowed})"
        total = int(get(client, API, **{"$select": "count(*) AS n", "$where": where})[0]["n"])
        count = min(total, limit)
        if not count:
            raise ValueError("No qualifying title records")
        signature = {"revision": info["source_revision"], "where": where, "limit": count}
        manifest = staging / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != signature:
            raise ValueError(f"Snapshot changed. Archive {staging} before starting a new collection.")
        save_json(manifest, signature)
        seen = set()
        temporary = staging / "vehicles.csv"
        fields = [":id", *info["schema"]]
        with temporary.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fields)
            writer.writeheader()
            for offset in range(0, count, 1000):
                size = min(1000, count - offset)
                page = staging / f"page-{offset:09}.json"
                if page.exists():
                    rows = json.loads(page.read_text())
                else:
                    rows = get(client, API, **{
                        "$select": ", ".join(fields), "$where": where,
                        "$order": "date_of_vehicle_sale DESC, :id ASC",
                        "$limit": size, "$offset": offset,
                    })
                if not isinstance(rows, list) or len(rows) != size:
                    raise ValueError(f"Page at offset {offset} has an unexpected size. "
                                     "Check the published revision or discard the incomplete cache page.")
                if any(not isinstance(row, dict) or row.get(":id") in (None, "") for row in rows):
                    raise ValueError(f"Page at offset {offset} has missing or malformed row IDs")
                if not page.exists():
                    save_json(page, rows)
                    time.sleep(0.35)
                for row in rows:
                    key = str(row[":id"])
                    if key in seen:
                        raise ValueError("Repeated API row ID. Verify the snapshot revision.")
                    seen.add(key)
                    writer.writerow(row)
                print(f"Collected {len(seen):,} of {count:,}", flush=True)
        if len(seen) != count:
            raise ValueError(f"Expected {count} rows; found {len(seen)}")
        after = get(client, VIEW)
        if info["source_revision"] != [after.get("rowsUpdatedAt"), after.get("viewLastModified")]:
            raise ValueError("Publisher changed the snapshot during collection")
        save_json(META, {**info, **signature, "status": "collected",
                         "collected_at_utc": datetime.now(timezone.utc).isoformat(),
                         "selected_title_labels": title_types, "matching_title_rows": total,
                         "raw_sha256": sha256(temporary.read_bytes()).hexdigest(),
                         "collected_rows": len(seen), "order": "date_of_vehicle_sale DESC, :id ASC"})
        temporary.replace(RAW)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--limit", type=int, default=20000)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        with session() as client:
            if args.inspect_only:
                print(json.dumps(inspect(client), indent=2))
            else:
                collect(client, args.limit)
    except (ValueError, requests.RequestException) as error:
        parser.exit(1, f"Collection unavailable: {error}\n")


if __name__ == "__main__":
    main()
