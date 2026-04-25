import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


SEED = 42


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred) ** 0.5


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

    categorical_features = [
        "language",
        "publisher",
        "bookFormat",
    ]

    numeric_features = [
        col for col in features if col not in categorical_features
    ]

    train = train[features + [target]].copy()
    val = val[features + [target]].copy()

    for col in categorical_features:
        train[col] = train[col].fillna("unknown").astype(str)
        val[col] = val[col].fillna("unknown").astype(str)

    for col in numeric_features:
        train[col] = pd.to_numeric(train[col], errors="coerce")
        val[col] = pd.to_numeric(val[col], errors="coerce")
        train[col] = train[col].fillna(train[col].median())
        val[col] = val[col].fillna(train[col].median())

    X_train = train[features]
    y_train = train[target]

    X_val = val[features]
    y_val = val[target]

    cat_feature_indices = [
        X_train.columns.get_loc(col)
        for col in categorical_features
    ]

    model = CatBoostRegressor(
        iterations=1000,
        depth=8,
        learning_rate=0.05,
        loss_function="MAE",
        eval_metric="MAE",
        random_seed=SEED,
        verbose=200,
    )

    model.fit(
        X_train,
        y_train,
        cat_features=cat_feature_indices,
        eval_set=(X_val, y_val),
        use_best_model=True,
    )

    preds = model.predict(X_val)

    mae = mean_absolute_error(y_val, preds)
    model_rmse = rmse(y_val, preds)
    r2 = r2_score(y_val, preds)

    print("\n=== CATBOOST RESULTS ===")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {model_rmse:.4f}")
    print(f"R2: {r2:.4f}")


if __name__ == "__main__":
    main()
