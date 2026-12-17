"""Generate EDA and test diagnostics from collected data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeRegressor, plot_tree

from .evaluate import test_context
from .paths import CLEAN, FIGURES, REPORTS
from .preprocessing import FEATURES, TARGET, load_cleaned

sns.set_theme(style="whitegrid", palette="colorblind")


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def eda(frame):
    descriptions = []
    price = frame[TARGET]
    fig, ax = plt.subplots()
    sns.histplot(np.log10(price), bins=35, ax=ax)
    ax.set(title="Reported used EV sale prices", xlabel="log10(price in USD)", ylabel="Sale count")
    save(fig, "price_distribution")
    descriptions.append(("price_distribution", f"Median price was ${price.median():,.0f}; "
                         f"the 5th and 95th percentiles were ${price.quantile(.05):,.0f} "
                         f"and ${price.quantile(.95):,.0f}. The log axis reveals the low-price tail."))
    makes = frame.groupby("make")[TARGET].agg(["size", "median"]).query("size >= 30")
    if not makes.empty:
        fig, ax = plt.subplots()
        makes.nlargest(12, "median")["median"].sort_values().plot.barh(ax=ax)
        ax.set(title="Highest median sale prices by manufacturer", xlabel="Median price (USD)",
               ylabel="Manufacturer (at least 30 sales)")
        save(fig, "make_medians")
        descriptions.append(("make_medians", f"{makes['median'].idxmax()} led eligible makes "
                             f"with a median of ${makes['median'].max():,.0f}. Model mix may explain differences."))
    types = frame.groupby("electric_vehicle_type")[TARGET].median()
    fig, ax = plt.subplots()
    sns.boxplot(data=frame, x="electric_vehicle_type", y=TARGET, ax=ax)
    ax.set(yscale="log", title="Sale prices by plug-in powertrain", xlabel="Powertrain",
           ylabel="Sale price (USD, log scale)")
    save(fig, "powertrain")
    descriptions.append(("powertrain", "Group medians in USD were "
                         + ", ".join(f"{key} ${val:,.0f}" for key, val in types.items())
                         + ". The groups can differ in age and manufacturer mix."))
    coverage = frame.groupby("electric_vehicle_type")["electric_range"].agg(["count", "size"])
    descriptions[-1] = (descriptions[-1][0], descriptions[-1][1] + " Positive range coverage was "
                         + ", ".join(f"{100 * row['count'] / row['size']:.1f}% for {label}"
                                     for label, row in coverage.iterrows()) + ".")
    columns = {"vehicle_age": "Vehicle age (model years)", "odometer_reading": "Odometer (miles)",
               "electric_range": "Reported electric range (miles)"}
    for feature, label in columns.items():
        available = frame.dropna(subset=[feature])
        if len(available) < 3:
            continue
        sample = available.sample(min(len(available), 2500), random_state=42)
        fig, ax = plt.subplots()
        sns.scatterplot(data=sample, x=feature, y=TARGET, hue="electric_vehicle_type",
                        alpha=.35, s=18, ax=ax)
        ax.set(yscale="log", title=f"Sale price and {label.lower()}", xlabel=label,
               ylabel="Sale price (USD, log scale)")
        save(fig, feature)
        rho = available[[feature, TARGET]].corr(method="spearman").iloc[0, 1]
        grouped = []
        for label, group in available.groupby("electric_vehicle_type"):
            if len(group) >= 30 and group[feature].nunique() > 1:
                group_rho = group[[feature, TARGET]].corr(method="spearman").iloc[0, 1]
                grouped.append(f"{label} {group_rho:.2f} (n={len(group):,})")
        detail = " Within powertrain: " + ", ".join(grouped) + "." if grouped else ""
        descriptions.append((feature, f"Spearman correlation was {rho:.2f} across "
                             f"{len(available):,} complete pairs.{detail} Missing measurements may be selective."))
    numeric = [TARGET, *[key for key in columns if frame[key].notna().any()]]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(frame[numeric].corr(method="spearman"), annot=True, vmin=-1, vmax=1,
                cmap="vlag", ax=ax)
    ax.set(title="Spearman rank correlation between observed variables",
           xlabel="Variable", ylabel="Variable")
    save(fig, "correlation")
    descriptions.append(("correlation", "Pairwise complete rank correlations summarize monotone association. "
                         "Each cell may use a different sample, and causal claims require additional evidence."))
    monthly = frame.groupby(frame["date_of_vehicle_sale"].dt.to_period("M"))[TARGET].agg(
        ["size", "median"]).query("size >= 20")
    if not monthly.empty:
        fig, ax = plt.subplots()
        ax.plot(monthly.index.to_timestamp(), monthly["median"], marker=".")
        ax.set(title="Monthly median reported sale price", xlabel="Sale month",
               ylabel="Median price (nominal USD)")
        save(fig, "monthly_prices")
        descriptions.append(("monthly_prices", f"Across {len(monthly)} months with at least 20 sales, "
                             f"monthly medians ranged from ${monthly['median'].min():,.0f} to "
                             f"${monthly['median'].max():,.0f}. Composition and inflation may affect the trend."))
    pair = frame[numeric[:3]].dropna()
    if len(pair) >= 10 and len(pair.columns) >= 2:
        labels = {**columns, TARGET: "Sale price (USD)"}
        grid = sns.pairplot(pair.sample(min(len(pair), 350), random_state=42).rename(columns=labels),
                            diag_kind="hist", plot_kws={"alpha": .35, "s": 16})
        grid.fig.suptitle("Joint distributions in a reproducible sample", y=1.02)
        save(grid.fig, "pair_plot")
        descriptions.append(("pair_plot", "Complete-case pairs illustrate spread and possible interactions. "
                             "The sample can underrepresent vehicles with missing odometer data."))
    return descriptions


def interpret():
    pipeline, _, test = test_context()
    scored = test.copy()
    scored["prediction"] = pipeline.predict(test[FEATURES])
    scored["residual"] = scored[TARGET] - scored["prediction"]
    scored["absolute_error"] = scored["residual"].abs()
    fig, ax = plt.subplots()
    sns.scatterplot(data=scored, x=TARGET, y="prediction", alpha=.3, ax=ax)
    bounds = [min(scored[TARGET].min(), scored["prediction"].min()),
              max(scored[TARGET].max(), scored["prediction"].max())]
    ax.plot(bounds, bounds, linestyle="--", color="black")
    ax.set(title="Held-out observed and predicted prices", xlabel="Observed price (USD)",
           ylabel="Predicted price (USD)")
    save(fig, "actual_predicted")
    fig, ax = plt.subplots()
    sns.histplot(scored["residual"], bins=35, ax=ax)
    ax.axvline(0, color="black")
    ax.set(title="Held-out residual distribution", xlabel="Observed minus predicted price (USD)",
           ylabel="Sale count")
    save(fig, "residuals")
    fig, ax = plt.subplots()
    sns.scatterplot(data=scored, x="prediction", y="residual", alpha=.25, s=18, ax=ax)
    ax.axhline(0, color="black", linestyle="--")
    ax.set(title="Test residuals across predicted prices", xlabel="Predicted price (USD)",
           ylabel="Observed minus predicted price (USD)")
    save(fig, "residual_vs_predicted")
    sample = test.sample(min(len(test), 2500), random_state=42)
    importance = permutation_importance(pipeline, sample[FEATURES], sample[TARGET],
                                        scoring="neg_mean_absolute_error", n_repeats=5, random_state=42)
    rank = pd.Series(importance.importances_mean, index=FEATURES).sort_values()
    fig, ax = plt.subplots()
    rank.plot.barh(xerr=pd.Series(importance.importances_std, index=FEATURES).loc[rank.index], ax=ax)
    ax.set(title="Test permutation importance", xlabel="Mean increase in MAE (USD)", ylabel="Input feature")
    save(fig, "permutation_importance")
    rank.rename("mean_increase_mae_usd").to_csv(REPORTS / "permutation_importance.csv")
    scored["age_band"] = pd.cut(scored["vehicle_age"], [-1, 2, 5, 10, np.inf])
    scored["price_band"] = pd.cut(scored[TARGET], [0, 10000, 25000, 50000, np.inf])
    groups = []
    for label in ["make", "age_band", "price_band"]:
        summary = scored.groupby(label, observed=True)["absolute_error"].agg(["size", "mean"])
        summary = summary.query("size >= 20").rename_axis("group").reset_index()
        groups.append(summary.assign(dimension=label).rename(columns={"mean": "mae_usd"}))
    subgroups = pd.concat(groups, ignore_index=True)
    subgroups.to_csv(REPORTS / "test_subgroups.csv", index=False)
    makes = subgroups[subgroups["dimension"].eq("make")].nlargest(10, "size")
    if not makes.empty:
        fig, ax = plt.subplots()
        labels = makes["group"].astype(str) + " (n=" + makes["size"].astype(str) + ")"
        ax.barh(labels.iloc[::-1], makes["mae_usd"].iloc[::-1])
        ax.set(title="Test error by highest-volume manufacturers", xlabel="MAE (USD)",
               ylabel="Manufacturer and test count")
        save(fig, "subgroup_mae")
    scored.nlargest(10, "absolute_error")[
        ["make", "model", "vehicle_age", TARGET, "prediction", "absolute_error"]
    ].to_csv(REPORTS / "largest_errors.csv", index=False)
    estimator = pipeline.steps[-1][1]
    names = pipeline.steps[0][1].get_feature_names_out()
    for attribute in ("coef_", "feature_importances_"):
        if hasattr(estimator, attribute):
            pd.Series(getattr(estimator, attribute), index=names, name=attribute).to_csv(
                REPORTS / "model_parameters.csv")
    if isinstance(estimator, DecisionTreeRegressor):
        fig, ax = plt.subplots(figsize=(16, 7))
        plot_tree(estimator, feature_names=names.tolist(), max_depth=2, ax=ax, filled=True)
        ax.set_title("Top splits of the selected regression tree (USD)")
        save(fig, "decision_tree")
    return {"average_residual_usd": float(scored["residual"].mean()),
            "median_residual_usd": float(scored["residual"].median()),
            "median_absolute_error_usd": float(scored["absolute_error"].median()),
            "p90_absolute_error_usd": float(scored["absolute_error"].quantile(.90)),
            "highest_permutation_feature": rank.idxmax(),
            "highest_permutation_mae_usd": float(rank.max()),
            "largest_absolute_error_usd": float(scored["absolute_error"].max())}


def comparison():
    table = pd.read_csv(REPORTS / "model_comparison.csv")
    values = table.set_index("model")[["train_mae", "validation_mae", "cv_mae"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    values.rename(columns={"train_mae": "Train", "validation_mae": "Validation",
                           "cv_mae": "Temporal CV"}).plot.barh(ax=ax)
    ax.set(title="Generalization and fit across regressors", xlabel="Mean absolute error (USD)",
           ylabel="Regressor")
    save(fig, "model_comparison")


if __name__ == "__main__":
    import json
    notes = eda(load_cleaned(CLEAN))
    (REPORTS / "eda_findings.json").write_text(json.dumps(notes, indent=2))
    comparison()
    (REPORTS / "interpretation.json").write_text(json.dumps(interpret(), indent=2))
