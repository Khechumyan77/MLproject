# Used electric vehicle price prediction and market analysis

**French University in Armenia (UFAR) · Final Machine Learning assignment**

## 1. Introduction

Used plug-in vehicles vary in depreciation, mileage and market exposure. A model can estimate the historical sale price implied by observable characteristics and quantify how much uncertainty remains.

## 2. Problem Statement

Estimate the nominal USD amount reported paid for a used battery-electric vehicle (BEV) or plug-in hybrid (PHEV) in Washington. At prediction time a buyer or seller supplies the make, model, model year, powertrain, approximate sale date and optional odometer reading. The held-out scenario concerns later sales and vehicles unseen during training where identifiers are available.

## 3. Objectives

Trace real observations from the public API, document changes in the analytic cohort, study price associations, compare seven regression algorithms and evaluate a deployable pipeline on later transactions.

## 4. Data Sources

Washington State Department of Licensing publishes monthly title and registration activity. Its published dictionary confirms sale price, date, transaction type and a vehicle identifier. The U.S. government catalog identifies ODbL 1.0. Keep attribution and notices if sharing results or data, and consult the license about share-alike and access to derivative databases. [Washington DOL](https://data.wa.gov/Transportation/Electric-Vehicle-Title-and-Registration-Activity/rpr4-cgyd/about_data) · [Data.gov](https://catalog.data.gov/dataset/electric-vehicle-title-and-registration-activity) · [ODbL](https://opendatacommons.org/licenses/odbl/1-0/)

The collector checks the live metadata and samples field names, counts all rows and eligible transaction categories, and selects used positive-price plug-in title activity. It takes up to 20,000 recent qualifying rows ordered by sale date and row ID. This bound makes local training practical and concentrates the analysis on recent market conditions. Staged pages permit recovery within the same published revision. An original title may be the first Washington title for an already-used vehicle, so the paid amount and date are essential in defining eligibility.

Alternatives examined included the California Energy Commission’s public used-EV study data, which did not establish access to an equivalent row-level sale-price API, and MarketCheck’s sold summaries, which use advertised prices and require an API key. Washington’s separate title dataset is a potential official source, but comparable row-level price coverage and terminal reachability were unverified. [U.S. DOT study dataset](https://rosap.ntl.bts.gov/view/dot/61505) · [MarketCheck documentation](https://docs.marketcheck.com/docs/api/cars/market-insights/sold-vehicles-summary) · [Washington title data](https://data.wa.gov/Transportation/Vehicle-Title-Transactions-by-Department-of-Licens/cdk6-5kdf)

## 5. Dataset Description

The published row grain is a transaction. The target is the reported sale price in USD. The analytic fields combine numeric measurements, categorical labels, calendar dates and a grouping identifier. See the companion data dictionary for units and roles. The verification manifest records the raw CSV hash, date coverage, and counts by title type and powertrain. The profiling table tracks missingness and cardinality for all 34 fields.

## 6. Data Preprocessing

| Operation | Reason | Trade-off |
|---|---|---|
| Filter eligible used plug-in title transactions | Avoid registration renewals and missing-price sentinel | Reported prices can still reflect nonstandard transfers |
| Parse dates and numeric values | Reject impossible dates and model years | Some out-of-scope records may reflect rare valid cases |
| Deduplicate exact rows and ID/date/price matches | Reduce repeated administrative copies | Same-day, same-price resales can merge |
| Mark suspect odometer measurements missing | Keep the price observation without trusting the reading | Limited disclosure descriptions leave uncertainty |
| Retain extreme positive prices and audit tails | Preserve legitimate bargains and premium vehicles | Price reporting errors can affect fitted models |
| Normalize make, model and powertrain | Reduce fragmentation and simplify input | Trim and variant differences can remain unresolved |

Age is calculated at sale. For advance model years it is floored at zero. Mileage per year is undefined at age zero and imputed inside the fitted pipeline. Sale year and month support market analysis. Geographic fields, range and market calendar components stay outside the model because their coverage or stability at inference is uncertain. DOL ID is used only for data partitioning. Price, tax eligibility, administrative statuses and VIN are excluded from predictors.

## 7. Exploratory Data Analysis

Examine the log price distribution, robust group medians, BEV/PHEV box plots, mileage, age and range scatterplots, pairwise rank correlations, monthly medians and a reproducible pair-plot sample. Manufacturer rankings require at least 30 sales. Monthly medians require 20. Time trends in nominal price may reflect composition, policy, and inflation. In this sample the pooled range–price correlation reverses sign within both powertrains. Compare reporting coverage and vehicle composition before interpreting the pooled coefficient. The negative age and mileage associations motivate their inclusion as predictors and comparing nonlinear with linear models. Descriptive effects may motivate model inspection and never establish causation.

## 8. Machine Learning Methodology

Split at sale-day boundaries near the 70th and 85th percentiles. Keep all sales on any one day together. If a vehicle appears in later splits, remove its earlier rows so the main evaluation tests generalization to unseen vehicles. This can shift split sizes and overrepresent low-frequency sellers. Use the title transaction date as a proxy for the earliest that a label could be known. Training records must be filed before validation starts, and validation records must be filed before test starts. Missing filing dates and filings dated before the sale cannot support these availability checks. The run evidence reconciles exclusions after the vehicle purge. Each expanding fold applies the same earlier-record rule. This reduces usable observations and favors promptly filed validation cases. The actual public release date can be later because the state publishes monthly. Missing identifiers limit the identity guarantee. A random split would mix market periods and make forecasting performance harder to interpret.

Use three chronological expanding CV folds. Inside each fold, purge earlier observations with IDs seen in that fold’s validation block. Imputation, scaling and one-hot encoding are fit inside the pipeline. A median is robust to large numeric deviations and a missingness indicator is available for features missing in training. Rare categories are pooled within each training fold. Scale numeric features for linear regressors so the penalty is less sensitive to measurement units. [scikit-learn leakage guidance](https://scikit-learn.org/1.6/common_pitfalls.html)

## 9. Model Development

Ordinary least squares predicts a weighted sum of features and minimizes the sum of squared residuals, Σ(y − ŷ)². Squaring penalizes large errors heavily. Ridge adds αΣβ², shrinking correlated coefficients. Lasso adds αΣ|β| and can set some coefficients to zero. Larger α reduces variance at the cost of greater bias.

| Model | Why compare it | Main controls and limitations |
|---|---|---|
| Median dummy | Reference for MAE | Ignores predictors and generally underfits |
| Linear regression | Fast additive benchmark | Correlated inputs destabilize individual coefficients and relationships may be nonlinear |
| Ridge | Stabilizes correlated mileage and age variables | Alpha controls shrinkage and strong penalties underfit |
| Lasso | Shrinks and can eliminate weak terms | Alpha controls sparsity and correlated signals can be selected unevenly |
| Decision tree | Handles thresholds and interactions | Depth and leaf size control variance. Predictions change abruptly at splits |
| Random forest | Averages bootstrapped trees to reduce variance | Leaf size and feature sampling control flexibility. Training and inference cost more |
| Gradient boosting | Models residual patterns sequentially | Depth and learning rate control overfitting. Training is sequential |

A regression tree chooses the feature and threshold that most reduce within-leaf squared error. Its prediction is the mean target in the resulting leaf. The search compares compact parameter grids with CV MAE and reports default-model validation MAE alongside tuned results.

## 10. Model Evaluation

For residual e = y − ŷ, **MAE** = mean(|e|), in USD. **MSE** = mean(e²), in USD squared, and emphasizes large misses. **RMSE** = sqrt(MSE), in USD, and remains tail-sensitive. **R²** = 1 − Σe² / Σ(y − mean(y))². Negative R² indicates larger squared error than the reference test mean. **MAPE** = 100 × mean(|e / y|), which is unstable for very small prices. WAPE = 100 × Σ|e| / Σy, a relative aggregate that does not divide by each sale's price. It summarizes total absolute error relative to the total price, not per-sale accuracy. Use MAE as the primary practical measure and compare with a median baseline fitted on train.

## 11. Model Comparison

Compare training and validation errors, forward CV mean and variability, tuning time and validation batch latency. A high training MAE can signal underfitting. A large gap can indicate overfitting or a change in the market mix. Timing measures depend on hardware and sample size.

## 12. Best Model Selection

Keep candidates within 3% of minimum validation MAE. Rank by validation MAE (40%), CV MAE (30%), positive train-to-validation gap (15%), interpretability tier (10%) and prediction latency (5%). Test the selected training-fit pipeline and training-median baseline on the frozen final block. The test set has no role in selecting the estimator or tuning parameters.

## 13. Model Interpretation

Use permutation importance in USD on held-out data, estimator parameters where available, test residuals, actual-versus-predicted prices and subgroup errors. Permutation can understate correlated features because substitute information remains. The residual sign distinguishes underestimation from overestimation. Group-level MAE is shown with counts and group boundaries. Large errors can suggest omitted variables but do not prove what caused a specific misprediction.

## 14. Conclusions

The data documentation supports a Washington used-vehicle regression study. The following run results quantify how much improvement the chosen estimator delivered over the training-median baseline. Its error across price tiers is relevant when deciding whether an estimate is usable for a particular vehicle.

## 15. Limitations

Washington transactions do not represent other markets, and titles can lag the actual sale date. Reporting error, sample selection, missing battery health, trim and vehicle condition can affect the estimate. The latest-20,000 sampling window truncates the first month, and the end of the published transaction window can underrepresent sales with long filing delays. Reported prices can include very low transaction values. Chronological validation accounts for some drift but cannot guarantee future accuracy. Observational price patterns do not establish causal effects.

## 16. Future Work

Compare additional chronological cohorts. Evaluate the effect of alternate tail policies using training and validation. Investigate compatible battery-health measurements and a clean external validation dataset, and develop calibrated prediction intervals.

## 17. References

- [Washington DOL Open Data schema and notes](https://data.wa.gov/Transportation/Electric-Vehicle-Title-and-Registration-Activity/rpr4-cgyd/about_data)
- [Data.gov catalog record](https://catalog.data.gov/dataset/electric-vehicle-title-and-registration-activity)
- [Open Data Commons, Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/)
- [Socrata SoQL reference](https://dev.socrata.com/docs/queries/)
- [scikit-learn cross-validation guide](https://scikit-learn.org/1.6/modules/cross_validation.html)
- [scikit-learn permutation importance](https://scikit-learn.org/1.6/modules/permutation_importance.html)

## Run evidence

Collected 20,000 rows on 2026-12-07T09:11:34.865958+00:00. The published view had 1,964,093 rows, including 150,282 records that met the API title filter.

The 34 raw columns include the Socrata row ID. Observed sale dates ran from 2026-04-24 through 2026-10-31. Title counts were Transfer Title 10,370, Original Title 9,630. Powertrain counts were Battery Electric Vehicle (BEV) 15,853, Plug-in Hybrid Electric Vehicle (PHEV) 4,147.

| Cleaning measure | Count |
|---|---:|
| raw rows | 20,000 |
| raw columns | 34 |
| ineligible transaction | 0 |
| invalid or unreported price | 0 |
| invalid sale date | 0 |
| invalid model year | 0 |
| duplicate snapshot rows | 0 |
| repeated identified sale | 0 |
| odometer values set missing | 97 |
| electric range values set missing | 12,979 |
| prices under 500 retained | 81 |
| prices over 150000 retained | 21 |
| clean rows | 20,000 |
| missing vehicle ids | 0 |

### Raw numeric profile

| Field | Mean | SD | Min | Median | Max |
|---|---:|---:|---:|---:|---:|
| sale_price | 30,899.2 | 19,894.4 | 1.0 | 28,569.0 | 693,000.0 |
| model_year | 2,022.2 | 2.9 | 1,998.0 | 2,023.0 | 2,027.0 |
| odometer_reading | 37,919.3 | 32,539.3 | 0.0 | 28,612.5 | 992,418.0 |
| electric_range | 34.6 | 73.5 | 0.0 | 0.0 | 337.0 |

The raw range profile includes zero values. See the powertrain chart interpretation for cleaned range coverage and the CSV profile for full percentiles and missingness.

### Price Distribution

Median price was $28,569; the 5th and 95th percentiles were $5,359 and $62,500. The log axis reveals the low-price tail.

![price_distribution](figures/price_distribution.png)

### Make Medians

PORSCHE led eligible makes with a median of $74,000. Model mix may explain differences.

![make_medians](figures/make_medians.png)

### Powertrain

Group medians in USD were BEV $28,480, PHEV $28,995. The groups can differ in age and manufacturer mix. Positive range coverage was 18.1% for BEV, 100.0% for PHEV.

![powertrain](figures/powertrain.png)

### Vehicle Age

Spearman correlation was -0.61 across 20,000 complete pairs. Within powertrain: BEV -0.57 (n=15,853), PHEV -0.73 (n=4,147). Missing measurements may be selective.

![vehicle_age](figures/vehicle_age.png)

### Odometer Reading

Spearman correlation was -0.55 across 19,903 complete pairs. Within powertrain: BEV -0.50 (n=15,766), PHEV -0.74 (n=4,137). Missing measurements may be selective.

![odometer_reading](figures/odometer_reading.png)

### Electric Range

Spearman correlation was -0.32 across 7,021 complete pairs. Within powertrain: BEV 0.63 (n=2,874), PHEV 0.18 (n=4,147). Missing measurements may be selective.

![electric_range](figures/electric_range.png)

### Correlation

Pairwise complete rank correlations summarize monotone association. Each cell may use a different sample, and causal claims require additional evidence.

![correlation](figures/correlation.png)

### Monthly Prices

Across 7 months with at least 20 sales, monthly medians ranged from $25,990 to $29,360. Composition and inflation may affect the trend.

![monthly_prices](figures/monthly_prices.png)

### Pair Plot

Complete-case pairs illustrate spread and possible interactions. The sample can underrepresent vehicles with missing odometer data.

![pair_plot](figures/pair_plot.png)

### Development comparison

| Model | Train MAE | Val MAE | Val MSE | Val RMSE | Val R² | CV MAE | Fit sec | Pred sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 3,630 | 5,174 | 1.253e+08 | 1.119e+04 | 0.7116 | 5,873 | 10.1 | 0.01809 |
| Gradient Boosting | 4,991 | 5,875 | 8.84e+07 | 9,402 | 0.7964 | 5,867 | 16.06 | 0.005989 |
| Lasso | 5,362 | 6,447 | 1.928e+08 | 1.388e+04 | 0.556 | 6,098 | 3.727 | 0.004615 |
| Linear | 5,384 | 6,453 | 1.911e+08 | 1.382e+04 | 0.56 | 6,097 | 0.3147 | 0.004803 |
| Ridge | 5,377 | 6,455 | 1.915e+08 | 1.384e+04 | 0.5589 | 6,091 | 0.3399 | 0.006467 |
| Decision Tree | 6,041 | 6,770 | 1.535e+08 | 1.239e+04 | 0.6464 | 7,152 | 0.8255 | 0.009037 |
| Dummy | 1.186e+04 | 1.27e+04 | 4.408e+08 | 2.099e+04 | -0.0151 | 1.218e+04 | 0.1425 | 0.004281 |

![Model comparison](figures/model_comparison.png)

Random Forest was selected with validation MAE $5,174.12, CV MAE $5,873.16 and a train-to-validation MAE gap of $1,543.78. The minimum validation MAE came from Random Forest ($5,174.12), while Gradient Boosting had the lowest mean CV MAE ($5,867.22). The dummy validation MAE was $12,701.74. Tuning and training took 10.10 seconds for the selected estimator. Tuned settings were {"randomforestregressor__max_features": 0.6, "randomforestregressor__min_samples_leaf": 4}. The comparison CSV includes fold variability and the initial validation errors.

Gradient Boosting had the lowest validation RMSE ($9,402 vs. $11,192 for Random Forest). This favors it when large errors receive more weight. The selection rule prioritized performance in average absolute dollars.

### Test results · Random Forest

| Model | MAE | RMSE | MSE | R² | MAPE (%) | WAPE (%) |
|---|---:|---:|---:|---:|---:|---:|
| selected model | 5,098.711 | 12,607.896 | 158,959,043.666 | 0.595 | 841.287 | 17.380 |
| dummy median | 11,433.410 | 19,812.263 | 392,525,758.749 | -0.001 | 3,074.482 | 38.974 |

Split windows: train 2026-04-24 to 2026-08-24 (11,100 rows), validation 2026-08-25 to 2026-09-18 (887 rows), test 2026-09-19 to 2026-10-31 (3,129 rows).

### Split reconciliation

| Group | Sale window | Vehicle overlap | Missing filing | Pre-sale filing | Late filing | Kept |
|---|---:|---:|---:|---:|---:|---:|
| train | 13,901 | 107 | 0 | 0 | 2,694 | 11,100 |
| validation | 2,970 | 8 | 0 | 0 | 2,075 | 887 |
| test | 3,129 | 0 | 0 | 0 | 0 | 3,129 |

Of 20,000 cleaned sales, 15,116 entered the split and 4,884 did not. Categories are sequential and do not overlap. A filing on the cutoff date is treated as late. The later test window uses the outcomes available in the frozen snapshot, without a further filing cutoff.

The 16 test prices below $500 accounted for 95.1% of the model's summed absolute percentage errors. All positive prices are still included in MAE, MAPE and WAPE. WAPE does not divide by each transaction's price.

Test MAE was $5,098.71, a 55.4% reduction relative to the training-median baseline ($11,433.41). Reporting delays and vehicle overlap checks reduce the development partitions below the nominal ratios.

Mean residual was $-1,219.46. The highest permutation importance was make. The largest absolute miss was $524,598.14.

Median absolute error was $3,301; 90% of absolute errors were at most $10,323. Shuffling the leading input increased MAE by $3,735 on the permutation sample.

The diagonal marks exact predictions. The most expensive observations can dominate RMSE.

![actual_predicted](figures/actual_predicted.png)

Positive residuals indicate underestimation and negative residuals indicate overestimation.

![residuals](figures/residuals.png)

Vertical spread shows how prediction errors vary across predicted price levels.

![residual_vs_predicted](figures/residual_vs_predicted.png)

Longer positive bars indicate a larger average increase in MAE after shuffling.

![permutation_importance](figures/permutation_importance.png)

Manufacturer MAE reflects its sample, conditions and price distribution.

![subgroup_mae](figures/subgroup_mae.png)

| Dimension | Group | Test n | MAE (USD) |
|---|---|---:|---:|
| make | TESLA | 824 | $6,214 |
| make | NISSAN | 312 | $3,065 |
| make | KIA | 238 | $3,750 |
| make | CHEVROLET | 208 | $2,513 |
| make | HYUNDAI | 184 | $3,730 |
| age_band | (-1.0, 2.0] | 1282 | $6,135 |
| age_band | (2.0, 5.0] | 1297 | $4,422 |
| age_band | (5.0, 10.0] | 387 | $5,123 |
| age_band | (10.0, inf] | 163 | $2,275 |
| price_band | (0.0, 10000.0] | 324 | $7,584 |
| price_band | (10000.0, 25000.0] | 968 | $4,652 |
| price_band | (25000.0, 50000.0] | 1558 | $3,938 |
| price_band | (50000.0, inf] | 279 | $10,242 |

The largest error was a LAMBORGHINI REVUELTO recorded at $689,000, with a prediction of $164,402. The record needs external verification to determine whether condition or price reporting explains the miss.
