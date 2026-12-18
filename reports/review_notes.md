# Project review · 2026-12-11

This is a revised copy of the uploaded project. The original ZIP was not modified. The raw CSV, raw metadata and rebuilt cleaned CSV are byte-for-byte unchanged. The cached API pages were not in the supplied archive; collection changes were checked offline with representative cached pages, not against a new live download.

## Confirmed issues and fixes

- **Archived API pages could be incomplete.** The former collector validated the length of newly downloaded pages, but not reused pages. It now checks both, rejects missing IDs and validates the total before publishing. Newly collected snapshots record the CSV SHA-256. Notebook 01 checks that fingerprint, or the known archived digest for the same legacy snapshot.
- **The documented terminal recipe omitted mandatory inputs to reporting.** The new `python -m src.notebook_workflow` entry point verifies the existing snapshot, executes every stage, and rebuilds the Markdown, PDF and PowerPoint outputs without Jupyter or another data download. The nine notebooks still run as before.
- **The split did not account for exclusions in its metrics.** Each window now records the counts that survive each rule. An absent or pre-sale filing date is rejected in the development cutoff check instead of making an untrustworthy price available earlier. This did not affect any row in the supplied sample, and neither dates, cohorts, feature list nor estimator-selection rule were retuned.
- **MAPE alone overstated the typical scale of the error.** Nothing was dropped to change MAPE. WAPE and the contribution of low-price rows are now reported alongside the original metrics. MAPE remains 841.29%; 16 reported prices below $500 contributed 95.11% of the sum of per-sale percentage errors. MAE remains the primary error metric.
- **CLI inputs and interruptions had rough edges.** The CLI now rejects out-of-range dates before feature construction, catches interrupted input cleanly and checks that the estimate is finite and nonnegative.

## Reconciliation and results

| Window | Before filtering | Vehicle overlap | Filing at or after cutoff | Kept |
|---|---:|---:|---:|---:|
| Train | 13,901 | 107 | 2,694 | 11,100 |
| Validation | 2,970 | 8 | 2,075 | 887 |
| Test | 3,129 | 0 | 0 | 3,129 |
| **Total** | **20,000** | **115** | **4,769** | **15,116** |

Processing date is still only a proxy for label availability; the public release can lag. Train and validation favor quicker filings. No further filing cutoff is applied to test outcomes in the frozen snapshot. The allocation is therefore not 70/15/15 after filtering.

| Test measure | Random Forest | Training-median baseline |
|---|---:|---:|
| MAE | $5,098.71 | $11,433.41 |
| RMSE | $12,607.90 | $19,812.26 |
| R² | 0.5947 | −0.0008 |
| WAPE | 17.38% | 38.97% |

WAPE is total absolute dollar error divided by total reported price, not a percentage of predictions that were correct.

## Verified

- 19 automated tests pass; the original archive had 10 passing tests.
- All nine notebooks executed and retain their outputs.
- Data, model and reports regenerate from the frozen CSV; the original model and baseline test metrics match after the rerun.
- Prediction CLI succeeds on the documented Tesla example and an unseen category with missing mileage.
- The raw CSV and metadata hashes match the archive. No external dataset was pulled.
- Dependency versions for this rerun are in `reports/review_environment.txt`. The older `offline_environment.txt` is historical, not an install lockfile.

## What to try next

Use another time window before changing the model. With these evaluation dates, sale year varies very little and the numeric `model_year` and `vehicle_age` features are almost perfectly correlated. A forward-only validation ablation of year, age and the derived mileage rate would show which features generalize; avoid selecting changes from these already-reviewed test results. Additional geography, trim and battery-health data would need reliable collection and a new holdout.
