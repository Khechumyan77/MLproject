# Project progress

## Completed

- Verified and preserved the existing raw CSV and collection metadata. Snapshot source count was 1,964,093, with 150,282 matching title records. The CSV contained 20,000 eligible sales, 34 fields and unique Socrata IDs. Sale dates span April 24 to October 31, 2026. The verification manifest records the SHA-256 checksum.
- Generated field profiling, numeric statistics, cleaned data, an exclusion and recoding audit, engineered features, figures and a cohort analysis. All 20,000 records remained. Cleaning set 97 odometer observations and 12,979 range observations to missing.
- Fixed the geographic field mapping to the live `state_of_residence` schema. Kept transaction date for label availability checks and excluded it from model features.
- Trained and tuned seven regressors with expanding time folds. Used 11,100 training, 887 validation and 3,129 test transactions after vehicle purging and the filing cutoffs. Verified vehicle-disjoint date-ordered partitions.
- Selected Random Forest after development comparison. Test MAE was $5,098.71, RMSE $12,607.90 and R² 0.5947 on 3,129 transactions. Median benchmark test MAE was $11,433.41. Saved the full fitted pipeline.
- Generated model parameters, test residual and permutation diagnostics, subgroup MAE and a large-errors table. Tested known-category and unseen-category CLI inputs with the saved pipeline.
- Executed and saved results in all nine Jupyter notebooks. Standard out-of-process kernels were blocked by terminal socket restrictions. The in-process Jupyter Python kernel ran every code cell and captured real outputs and figures.
- Regenerated the Markdown and PDF technical report and the 15-slide presentation. Updated the data dictionary, oral defense guide and README.
- Requests 2.32.5 warned because it accepts chardet versions below 6 while ReportLab already used 7.7.0. Installed Requests 2.34.2 from a cached wheel in the same virtual environment and updated its pin. Verified warning-free import with warnings treated as errors and ran `pip check` successfully.
- Passed the 10-test pytest suite, including a regression test for as-of label availability. Confirmed the raw CSV and metadata still match their original checksums.

## Decisions and limitations

- Preserved the user-collected snapshot without any new API download.
- Used the processing date as a proxy for label availability. It does not guarantee public availability on the same day. The filing cutoff shrank validation and favors quicker filings.
- Used price-unit errors as the primary performance evidence. The 841.3% test MAPE is distorted by transactions with very small reported prices.
- Preserved extreme positive prices because the published source alone cannot establish that they are erroneous. The forest has substantial outlier errors. It has not been validated on another location or a later data release.

## Review on December 11, 2026

- Preserved the raw snapshot and reproduced the same cleaned CSV, temporal partitions and held-out scores.
- Added validation for cached API pages and snapshot checksums, row-exclusion accounting and WAPE to explain the low-price tail without filtering it out.
- Added an end-to-end terminal command for regenerating reports from the frozen snapshot, and hardened CLI validation and cancellation.
- Ran all nine notebooks, regenerated the PDF and slides, and passed 19 automated tests. See `REVIEW_NOTES.md` for the evidence and limitations.
