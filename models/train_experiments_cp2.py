from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42
TARGET = "price"

FEATURES = [
    "rating",
    "numRatings",
    "pages",
    "likedPercent",
    "language",
    "publisher",
    "bookFormat",
    "title_length",
    "description_length",
    "author_count",
    "genres_count",
    "log_numRatings",
]

NUMERIC_FEATURES = [
    "rating",
    "numRatings",
    "pages",
    "likedPercent",
    "title_length",
    "description_length",
    "author_count",
    "genres_count",
    "log_numRatings",
]

CATEGORICAL_FEATURES = [
    "language",
    "publisher",
    "bookFormat",
]


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred) ** 0.5


def evaluate(name, model, x_train, y_train, x_val, y_val, comment):
    model.fit(x_train, y_train)
    preds = model.predict(x_val)

    result = {
        "model": name,
        "mae": mean_absolute_error(y_val, preds),
        "rmse": rmse(y_val, preds),
        "r2": r2_score(y_val, preds),
        "comment": comment,
    }

    print(
        f"{name}: "
        f"MAE={result['mae']:.4f}, "
        f"RMSE={result['rmse']:.4f}, "
        f"R2={result['r2']:.4f}"
    )

    return result, model


def build_preprocessor():
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def prepare_catboost_frame(df):
    frame = df[FEATURES + [TARGET]].copy()

    for col in CATEGORICAL_FEATURES:
        frame[col] = frame[col].fillna("unknown").astype(str)

    for col in NUMERIC_FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame[col] = frame[col].fillna(frame[col].median())

    return frame


def train_catboost_grid(train, val):
    train_cb = prepare_catboost_frame(train)
    val_cb = prepare_catboost_frame(val)

    x_train = train_cb[FEATURES]
    y_train = train_cb[TARGET]

    x_val = val_cb[FEATURES]
    y_val = val_cb[TARGET]

    cat_indices = [x_train.columns.get_loc(col) for col in CATEGORICAL_FEATURES]

    grid = ParameterGrid(
        {
            "depth": [6, 8],
            "learning_rate": [0.03, 0.05],
            "iterations": [700],
        }
    )

    best_result = None
    best_model = None
    results = []

    for params in grid:
        name = (
            "CatBoost_"
            f"depth={params['depth']}_"
            f"lr={params['learning_rate']}_"
            f"iter={params['iterations']}"
        )

        model = CatBoostRegressor(
            iterations=params["iterations"],
            depth=params["depth"],
            learning_rate=params["learning_rate"],
            loss_function="MAE",
            eval_metric="MAE",
            random_seed=SEED,
            verbose=False,
        )

        model.fit(
            x_train,
            y_train,
            cat_features=cat_indices,
            eval_set=(x_val, y_val),
            use_best_model=True,
        )

        preds = model.predict(x_val)

        result = {
            "model": name,
            "mae": mean_absolute_error(y_val, preds),
            "rmse": rmse(y_val, preds),
            "r2": r2_score(y_val, preds),
            "comment": "CatBoost hyperparameter grid search",
        }

        print(
            f"{name}: "
            f"MAE={result['mae']:.4f}, "
            f"RMSE={result['rmse']:.4f}, "
            f"R2={result['r2']:.4f}"
        )

        results.append(result)

        if best_result is None or result["mae"] < best_result["mae"]:
            best_result = result
            best_model = model

    return results, best_model, best_result


def main():
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")

    train = train[FEATURES + [TARGET]].copy()
    val = val[FEATURES + [TARGET]].copy()

    x_train = train[FEATURES]
    y_train = train[TARGET]

    x_val = val[FEATURES]
    y_val = val[TARGET]

    preprocessor = build_preprocessor()

    experiments = {
        "LinearRegression_baseline": (
            LinearRegression(),
            "Simple linear baseline",
        ),
        "Ridge": (
            Ridge(alpha=1.0),
            "Linear model with L2 regularization",
        ),
        "KNN": (
            KNeighborsRegressor(n_neighbors=15),
            "Distance-based baseline",
        ),
        "RandomForest": (
            RandomForestRegressor(
                n_estimators=300,
                max_depth=14,
                min_samples_leaf=2,
                random_state=SEED,
                n_jobs=-1,
            ),
            "Bagging ensemble",
        ),
        "ExtraTrees": (
            ExtraTreesRegressor(
                n_estimators=300,
                max_depth=14,
                min_samples_leaf=2,
                random_state=SEED,
                n_jobs=-1,
            ),
            "Randomized tree ensemble",
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=3,
                random_state=SEED,
            ),
            "Gradient boosting ensemble",
        ),
    }

    results = []
    best_sklearn_model = None
    best_sklearn_result = None

    for name, (estimator, comment) in experiments.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        result, fitted_model = evaluate(
            name,
            pipeline,
            x_train,
            y_train,
            x_val,
            y_val,
            comment,
        )

        results.append(result)

        if best_sklearn_result is None or result["mae"] < best_sklearn_result["mae"]:
            best_sklearn_result = result
            best_sklearn_model = fitted_model

    svd_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("svd", TruncatedSVD(n_components=30, random_state=SEED)),
            ("model", Ridge(alpha=1.0)),
        ]
    )

    svd_result, svd_model = evaluate(
        "Ridge_with_TruncatedSVD",
        svd_pipeline,
        x_train,
        y_train,
        x_val,
        y_val,
        "Dimensionality reduction experiment after one-hot encoding",
    )
    results.append(svd_result)

    catboost_results, best_catboost_model, best_catboost_result = train_catboost_grid(
        train,
        val,
    )
    results.extend(catboost_results)

    results_df = pd.DataFrame(results).sort_values("mae")

    Path("report").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    results_df.to_csv("report/experiments_cp2.csv", index=False)
    results_df.to_csv("models/experiments_cp2.csv", index=False)

    print("\n=== CP2 EXPERIMENTS ===")
    print(results_df)

    if best_catboost_result["mae"] <= best_sklearn_result["mae"]:
        joblib.dump(best_catboost_model, "models/final_model_catboost.joblib")
        print("\nFinal model: CatBoost")
    else:
        joblib.dump(best_sklearn_model, "models/final_model_sklearn.joblib")
        print(f"\nFinal model: {best_sklearn_result['model']}")


if __name__ == "__main__":
    main()
