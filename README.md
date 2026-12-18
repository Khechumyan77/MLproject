# Used Electric Vehicle Price Prediction and Market Analysis

A French University in Armenia (UFAR) final Machine Learning assignment. The project estimates reported used BEV and PHEV sale prices in nominal US dollars and compares seven regression algorithms on later Washington sales.

## Start here

[Open the complete notebook](notebooks/EV_Price_Prediction.ipynb) to see both parts of the assignment, including saved outputs:

- **Part I:** data collection, understanding, cleaning, preprocessing, EDA and feature engineering.
- **Part II:** training and selection of seven regressors, final evaluation, model interpretation and an example price prediction.

[Technical report (PDF)](reports/technical_report.pdf) · [Slides (PowerPoint)](reports/presentation.pptx) · [Local prediction demo](#predict)

## Results

The existing CSV was verified against the Socrata snapshot metadata and retained unchanged. The source had **1,964,093** records and **150,282** matching title transactions. The 34-field sample contains **20,000** sales from April 24 through October 31, 2026. All 20,000 remained after cleaning. The audit marked 97 unreliable odometer values and 12,979 nonpositive range values as missing.

Random Forest was selected with validation MAE **$5,174** and forward-CV MAE **$5,873**. On 3,129 later transactions, it achieved **$5,098.71 MAE**, **$12,607.90 RMSE**, and **0.5947 R²**. The training-median baseline MAE was **$11,433.41**, so the forest reduced MAE by 55.4%. Gradient Boosting had better validation RMSE and slightly lower CV MAE. Use the comparison CSV for all seven models and the technical report for the selection rationale.

Sale-day boundaries and label-availability cutoffs produced **11,100 train**, **887 validation** and **3,129 test** records. In addition to keeping vehicle IDs disjoint, the split uses title transaction date as a proxy for label availability. The public monthly release schedule can introduce further delay. The relatively small validation set favors promptly filed sales. In the included run,
vehicle overlap excluded 115 rows before filing cutoffs excluded a further 4,769.
See [test metrics and split audit](reports/test_metrics.json) for the row counts and [model comparison](reports/model_comparison.csv) for all seven models.

![Random Forest predictions compared with reported sale prices](reports/figures/actual_predicted.png)

## Source and license

Washington State Department of Licensing publishes title and registration activity. Positive sale prices are reported amounts paid. A zero price means unavailable. The API query uses used status, plug-in type, positive price, dated ownership change and original or transfer title categories. Keep source attribution and notices, and review the ODbL requirements when publicly sharing derivative data or its outputs. [Washington DOL dataset](https://data.wa.gov/Transportation/Electric-Vehicle-Title-and-Registration-Activity/rpr4-cgyd/about_data) · [Federal catalog](https://catalog.data.gov/dataset/electric-vehicle-title-and-registration-activity) · [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)

## Setup

From the project root on Linux or macOS with Python 3.12 and network access:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The direct dependency pins match the versions used in the completed run. Requests 2.34.2 supports the installed chardet 7.7.0 required by ReportLab. The isolated environment passed `pip check`. The collection lock uses POSIX file locking.

The repository includes the frozen dataset and fitted model. After setup, you can open the notebook to view the saved results or run the prediction demo without collecting fresh data or retraining.

## Inspect or collect data (optional)

```bash
python -m src.data_collection --inspect-only
python -m src.data_collection --limit 20000
```

If the verified raw snapshot already exists, skip both collection commands and start at the top of the complete notebook. For a fresh run, the first command displays live field definitions, observed sample field names, total volume and qualifying counts by transaction type. The second collects recent qualifying records, keeps interrupted pages in `data/raw/.collection/`, and finalizes the CSV and metadata after verification. Re-running collection reuses a completed snapshot. For a fresh run, archive the raw CSV, metadata and staging folder together. If anonymous access is rate limited and you have a Socrata app token, export `SOCRATA_APP_TOKEN` in the shell. Collection honors retry limits and rate-limit headers.

## Execute the notebook and build reports

```bash
python -m ipykernel install --prefix "$VIRTUAL_ENV" --name ufar-ev --display-name "UFAR EV"
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=ufar-ev --ExecutePreprocessor.timeout=3600 \
  notebooks/EV_Price_Prediction.ipynb
python -m src.reporting
```

Run the cells in order. The opening stage verifies the existing CSV before proceeding. On environments where kernel sockets are unavailable, use the in-process kernel instead:

```bash
python -m src.execute_notebooks
python -m src.reporting
```

Equivalent terminal route using the already collected CSV and metadata:

```bash
python -m src.notebook_workflow
```

This verifies the raw snapshot, runs the nine stages and regenerates the reports without
running a Jupyter kernel or re-downloading data. Use the notebook route to refresh cell
outputs too. For an older model shipped before split auditing, run the workflow to
regenerate it; load only model files you trust.

## Predict

To open the local browser form:

```bash
python predict_web.py
```

Open [localhost:8765](http://127.0.0.1:8765/) if your browser does not open automatically. This demo runs on your computer; it is not a hosted app.

For the terminal version:

```bash
python predict.py
python predict.py --vehicle TESLA "MODEL 3" BEV 2021 43000 2026-10-15
```

The CLI accepts make, model, BEV or PHEV, model year, odometer miles and expected sale date. Leave mileage blank if it is unknown. The seven pipeline inputs are make, model, EV type, model year, odometer miles, age at sale and miles per year. Unseen category values can be transformed by the fitted encoder.

## Project files and output

- `src/` contains API, preprocessing, fitting, evaluation, chart and report modules.
- `notebooks/` contains the single notebook with both parts of the assignment.
- `data/` receives the raw CSV, source metadata, and cleaned CSV.
- `models/` receives the selected training-fit joblib pipeline.
- `reports/` contains the technical report, data dictionary, slides, study guide and [historical review notes](reports/review_notes.md). The completed run includes figures, descriptive statistics, a cleaning audit, a model comparison, test metrics and diagnostics.
- `tests/` checks transport, cleaning, temporal separation and CLI validation.

## Limitations

The data represent Washington title records, overwhelmingly for Washington residents, and omit condition, battery health and trim. Prices are nominal, and results can change when the market mix changes. Selecting the most recent 20,000 qualifying transactions limits historical coverage. All sampled vehicle IDs were present. Rare categories and very high or low reported sale prices can produce large errors. MAPE is especially unstable for this cohort.
The metrics report pairs unfiltered MAPE with WAPE and quantifies how much the
under-$500 observations contribute, without excluding them or choosing a new model on the test set. The model estimates a historical transaction outcome for comparable vehicles, and the estimate is not a guaranteed sale price.
