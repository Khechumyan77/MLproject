# Oral defense study guide

**Used Electric Vehicle Price Prediction and Market Analysis · UFAR**

## Define the task in one sentence

Estimate a reported used BEV or PHEV sale price in nominal USD from technical characteristics known at the expected sale date.

## Questions about the data

**Where did the target come from?** The Washington DOL data dictionary defines it as the amount reported paid. A zero price indicates the value was unavailable. Our verified 20,000-sale sample came from 150,282 matching rows in a source with 1,964,093 transactions. All sampled prices were positive.

**Why exclude renewals?** Renewal updates permission to drive on public roads. Title activity is the better place to verify a reported sale. Positive price, used status, powertrain and sale date constrain the sample further.

**What is a duplicate?** Two source rows can describe one sale. Use exact duplicates and repeated ID, sale day and price to identify likely copies. Preserve sales on different dates. The key can group rare legitimate same-day sales at the same amount.

**Why keep extreme positive prices?** Price alone does not establish an error. Look for implausible values, explain the possible mechanisms, and inspect performance on high-value groups. A sensitivity analysis can compare alternative filters on development data.

**What does age mean?** Our approximation is the year of sale minus model year, floored at zero. Mileage per year is undefined at age zero. Neither variable uses today's year to describe historical transactions.

## Questions about training

**Why keep dates in order?** The use case forecasts later transactions. Time ordering tests the ability to generalize across changes in supply, incentives and features. Vehicle purging reduces dependence on previously observed vehicles. Title filing lagged sale by a median of 19 days. Applying label-availability cutoffs left 11,100 train, 887 validation and 3,129 test rows. The true public release can still lag the filing date. Of the 4,884 exclusions, 115 were due to vehicle overlap and 4,769 were filed on or after the applicable cutoff. These are separate counts after applying vehicle purging first.

**How does a pipeline reduce leakage?** Each CV fit learns medians, scaling and one-hot vocabulary from that fold’s earlier block. The transformation for a future row uses those frozen values. No target-derived eligibility flags are inputs.

**Why include a dummy model?** A constant training median is easy to deploy and minimizes training absolute loss. Any complex model should justify itself with better held-out estimates and acceptable practical costs.

**How do Ridge and Lasso differ?** Ridge penalizes squared coefficients. Lasso penalizes absolute coefficients. Ridge typically retains predictors and reduces instability. Lasso can make coefficients exactly zero, and correlated features may be selected unevenly.

**How do the trees differ?** One tree recursively reduces within-node squared error. A forest averages diverse trees; boosting adds small trees to reduce residual error sequentially. A shallow tree can miss important interactions, and deep leaves can memorize noise.

## Questions about evaluation and interpretation

**What does the observed $5,098.71 MAE mean?** The final Random Forest missed the reported price by $5,098.71 on average in absolute dollars on the 3,129 held-out transactions. The training-median benchmark missed by $11,433.41.

**Why can R² be negative?** The predictions can have a larger sum of squared errors than the test mean reference. It is separate from the deployable training-median benchmark.

**Why is MAPE secondary?** A small denominator amplifies modest dollar misses. A small reported price can disproportionately influence MAPE. The forest’s test MAPE was 841.3%, and 16 test sales had reported prices below $500. Those 16 sales accounted for about 95% of the model's summed percentage errors. WAPE was 17.38% because it divides total absolute error by total reported price rather than dividing by each sale's price. Absolute-dollar metrics still carry the main interpretation.

**Why does the smallest validation MAE sometimes lose?** Among models close to the lowest validation MAE, CV consistency, the train-to-validation gap, interpretability and latency can change the choice. The test remains untouched until the rule selects a model.

**Can feature importance establish causality?** Shuffling a feature tests dependence in a fitted prediction system. It cannot tell whether physically changing that feature would change price by the same amount.

**What would you check before deployment?** Verify the cohort counts, review validation and test dates, compare the model with its baseline, examine group errors and validate against sales from the intended market and time period.


## Questions about this run

**Why did all 20,000 rows survive cleaning?** The API already selected used, dated, positive-price title records. No row failed the subsequent price, date or model-year checks, and none met the duplicate rule. Cleaning still changed 97 odometer values and 12,979 range values to missing.

**Why choose Random Forest if Gradient Boosting had better RMSE?** The intended loss is average dollar error, and the forest’s validation MAE was $5,174.12 against $5,874.66 for boosting. The forest was the sole candidate within 3% of the best validation MAE. Boosting had lower validation RMSE and slightly lower CV MAE, which makes it a reasonable comparison when large errors are more costly.

**What can you say about electric range?** Range was present and positive for about 18% of BEVs and all sampled PHEVs. The pooled range–price rank correlation was −0.32, but it was +0.63 within observed BEVs and +0.18 within PHEVs. Group differences and selective reporting complicate the pooled number. It was excluded from predictive inputs.

**What was the largest miss?** A Lamborghini Revuelto reported at $689,000 was predicted at approximately $164,402. A VinFast VF 8 reported at $17,507 was predicted at approximately $177,128 and had only one corresponding make/model observation in training. These errors illustrate why the model needs review on sparsely represented vehicles and unusual transactions.

**Why do MAE and RMSE tell different stories?** Test MAE was $5,099 and RMSE was $12,608. The squared error from a few large misses raises RMSE sharply. High-priced vehicles over $50,000 averaged about $10,242 in absolute error, compared with $3,938 for those above $25,000 through $50,000.
