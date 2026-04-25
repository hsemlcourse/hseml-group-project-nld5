from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


SEED = 42

RAW_PATH = Path("data/raw/books.csv")
PROCESSED_DIR = Path("data/processed")


def clean_price(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"nan": np.nan, "None": np.nan, "": np.nan})
        .pipe(pd.to_numeric, errors="coerce")
    )


def main() -> None:
    df = pd.read_csv(RAW_PATH)

    print(f"Initial shape: {df.shape}")

    df = df.drop_duplicates()

    df["price"] = clean_price(df["price"])
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["numRatings"] = pd.to_numeric(df["numRatings"], errors="coerce")
    df["pages"] = pd.to_numeric(df["pages"], errors="coerce")
    df["likedPercent"] = pd.to_numeric(df["likedPercent"], errors="coerce")

    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0]

    df["title_length"] = df["title"].astype(str).str.len()
    df["description_length"] = df["description"].astype(str).str.len()
    df["author_count"] = df["author"].astype(str).str.count(",") + 1
    df["genres_count"] = df["genres"].astype(str).str.count(",") + 1
    df["log_numRatings"] = np.log1p(df["numRatings"])

    q1 = df["price"].quantile(0.25)
    q3 = df["price"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    df = df[(df["price"] >= lower) & (df["price"] <= upper)]

    if "pages" in df.columns:
        df = df[(df["pages"].isna()) | (df["pages"].between(1, 3000))]

    train_val, test = train_test_split(
        df,
        test_size=0.15,
        random_state=SEED,
    )

    train, val = train_test_split(
        train_val,
        test_size=0.1765,
        random_state=SEED,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_DIR / "books_clean.csv", index=False)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print(f"Clean shape: {df.shape}")
    print(f"Train shape: {train.shape}")
    print(f"Val shape: {val.shape}")
    print(f"Test shape: {test.shape}")


if __name__ == "__main__":
    main()
