import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler


SEED = 42


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred) ** 0.5


def evaluate_model(name, model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)

    preds = model.predict(X_val)

    mae = mean_absolute_error(y_val, preds)
    model_rmse = rmse(y_val, preds)
    r2 = r2_score(y_val, preds)

    print(f"\n{name}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {model_rmse:.4f}")
    print(f"R2: {r2:.4f}")

    return {
        "model": name,
        "MAE": mae,
        "RMSE": model_rmse,
        "R2": r2,
    }


def main():
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")

    target = "price"

    features = [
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

    train = train[features + [target]].copy()
    val = val[features + [target]].copy()

    X_train = train[features]
    y_train = train[target]

    X_val = val[features]
    y_val = val[target]

    numeric_features = [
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

    categorical_features = [
        "language",
        "publisher",
        "bookFormat",
    ]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            random_state=SEED,
            n_jobs=-1,
        ),
    }

    results = []

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        result = evaluate_model(
            name,
            pipeline,
            X_train,
            y_train,
            X_val,
            y_val,
        )

        results.append(result)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("MAE")

    print("\n=== FINAL RESULTS ===")
    print(results_df)

    results_df.to_csv("models/results_baseline.csv", index=False)


if __name__ == "__main__":
    main()
