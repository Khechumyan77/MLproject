"""Fit seven pipelines, compare validation results, and freeze the winner."""
from hashlib import sha256
import json
from time import perf_counter

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

from .evaluate import metrics
from .paths import CLEAN, MODEL, REPORTS
from .preprocessing import FEATURES, TARGET, load_cleaned, preprocessor, split_with_audit, temporal_cv

SEED = 42


def candidates():
    return [
        ("Dummy", DummyRegressor(strategy="median"), {}, False, 0),
        ("Linear", LinearRegression(), {}, True, 1),
        ("Ridge", Ridge(), {"alpha": [.1, 10, 100]}, True, 2),
        ("Lasso", Lasso(max_iter=10000), {"alpha": [1, 20, 100]}, True, 2),
        ("Decision Tree", DecisionTreeRegressor(random_state=SEED),
         {"max_depth": [6, 12], "min_samples_leaf": [10, 30]}, False, 2),
        ("Random Forest", RandomForestRegressor(n_estimators=50, n_jobs=2, random_state=SEED),
         {"max_features": [.6, 1.0], "min_samples_leaf": [4, 15]}, False, 3),
        ("Gradient Boosting", GradientBoostingRegressor(n_estimators=100, random_state=SEED),
         {"max_depth": [2, 4], "learning_rate": [.05, .1]}, False, 3),
    ]


def fit(source=CLEAN):
    source_digest = sha256(source.read_bytes()).hexdigest()
    frame = load_cleaned(source)
    (train, valid, test), audit = split_with_audit(frame)
    folds = list(temporal_cv(train))
    rows, pipelines = [], {}
    for name, estimator, grid, scale, complexity in candidates():
        pipeline = make_pipeline(preprocessor(scale), estimator)
        start = perf_counter()
        pipeline.fit(train[FEATURES], train[TARGET])
        initial_mae = metrics(valid[TARGET], pipeline.predict(valid[FEATURES]))["mae"]
        prefix = pipeline.steps[-1][0]
        search = GridSearchCV(
            pipeline, {f"{prefix}__{key}": values for key, values in grid.items()},
            scoring="neg_mean_absolute_error", cv=folds,
            n_jobs=1, error_score="raise",
        )
        search.fit(train[FEATURES], train[TARGET])
        training = perf_counter() - start
        winner = search.best_estimator_
        train_mae = metrics(train[TARGET], winner.predict(train[FEATURES]))["mae"]
        start = perf_counter()
        prediction = winner.predict(valid[FEATURES])
        prediction_seconds = perf_counter() - start
        result = metrics(valid[TARGET], prediction)
        rows.append({"model": name, "train_mae": train_mae, "initial_validation_mae": initial_mae,
                     **{f"validation_{key}": value for key, value in result.items()},
                     "cv_mae": -search.best_score_,
                     "cv_mae_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                     "training_seconds": training, "prediction_seconds": prediction_seconds,
                     "complexity": complexity, "params": json.dumps(search.best_params_),
                     "validation_train_gap": result["mae"] - train_mae})
        pipelines[name] = winner
        print(f"{name}: validation MAE ${result['mae']:,.2f}", flush=True)
    table = pd.DataFrame(rows).sort_values("validation_mae")
    near = table[table["validation_mae"].le(table["validation_mae"].min() * 1.03)].copy()
    near["selection_score"] = (.40 * near["validation_mae"].rank(pct=True)
                               + .30 * near["cv_mae"].rank(pct=True)
                               + .15 * near["validation_train_gap"].clip(lower=0).rank(pct=True)
                               + .10 * near["complexity"].rank(pct=True)
                               + .05 * near["prediction_seconds"].rank(pct=True))
    name = near.sort_values(["selection_score", "validation_mae", "model"]).iloc[0]["model"]
    table["selection_score"] = table["model"].map(near.set_index("model")["selection_score"])
    table["selected"] = table["model"].eq(name)
    if sha256(source.read_bytes()).hexdigest() != source_digest:
        raise ValueError("Cleaned dataset changed while training; retry with a fixed snapshot")
    table.to_csv(REPORTS / "model_comparison.csv", index=False)
    pipeline = pipelines[name]
    pipeline.ev_split_summary_ = {
        label: {"rows": len(part), "first_day": str(part["date_of_vehicle_sale"].min().date()),
                "last_day": str(part["date_of_vehicle_sale"].max().date())}
        for label, part in zip(("train", "validation", "test"), (train, valid, test))
    }
    pipeline.ev_model_name_ = name
    pipeline.ev_data_digest_ = source_digest
    pipeline.ev_split_audit_ = audit
    temporary = MODEL.with_suffix(".tmp")
    joblib.dump(pipeline, temporary)
    temporary.replace(MODEL)
    return table


if __name__ == "__main__":
    print(fit().to_string(index=False))
