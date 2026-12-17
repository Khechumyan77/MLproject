# Washington DOL data dictionary

Field names below come from the publisher’s schema documentation. The complete live schema, data types and source definitions are in `data/raw/collection_metadata.json`. The snapshot has 33 published fields and one Socrata row identifier.

| API or derived field | Meaning and unit | Use |
|---|---|---|
| `make`, `model` | Vehicle manufacturer and model as decoded from VIN | Normalized categories |
| `model_year` | Manufacturer model year | Numeric predictor |
| `electric_vehicle_type` | Plug-in powertrain category | BEV or PHEV predictor |
| `odometer_reading` | Owner-reported odometer at titling, miles | Numeric predictor subject to quality checks |
| `odometer_code` | Odometer disclosure description | Quality check |
| `electric_range` | Published electric-only range, miles | Descriptive analysis only |
| `new_or_used_vehicle` | Whether sold by manufacturer to first owner | Eligibility |
| `sale_price` | Reported amount paid, nominal USD. Zero means unavailable | Regression target |
| `date_of_vehicle_sale` | Ownership change date | Temporal split and feature engineering |
| `transaction_type` | DOL administrative activity category | Eligibility |
| `transaction_date` | DOL administrative processing date | Approximate label availability for temporal evaluation only |
| `dol_vehicle_id` | Stable DOL identifier for a vehicle | Duplicate checks and split isolation |
| `:id` | Socrata row identifier | Stable pagination order within one revision |
| `vin_1_10` | First ten VIN characters | Excluded from the processed table and model |
| `county`, `state_of_residence` | Available registration geography | Coverage checks only. State is called `state` in the cleaned table. |
| `vehicle_age` | Sale calendar year minus model year, floored at zero | Numeric predictor |
| `miles_per_year` | Odometer miles divided by positive approximate age | Numeric predictor |
| `sale_year`, `sale_month` | Components of sale date | Market summaries |

The official documentation explicitly defines the **price** zero sentinel. No equivalent universal meaning was confirmed for odometer zero; it is kept unless the disclosure indicates an unreliable reading. Range zero is treated as unusable for electric-only range analysis because it does not provide a positive distance for either plug-in category. A missing value signifies a measurement unavailable in the snapshot, with no assumption about the cause. [Washington DOL field documentation](https://data.wa.gov/Transportation/Electric-Vehicle-Title-and-Registration-Activity/rpr4-cgyd/about_data)
