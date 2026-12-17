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
