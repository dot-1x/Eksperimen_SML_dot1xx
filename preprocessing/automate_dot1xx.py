"""Prepare chronological training, validation, and test datasets."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


PREPROCESSING_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PREPROCESSING_DIR.parent / "house_price_raw.csv"
DEFAULT_OUTPUT = PREPROCESSING_DIR / "house_price_preprocessing"

NUMERIC_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
]
CATEGORICAL_FEATURES = ["city", "statezip"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"


def preprocess(input_csv: Path) -> tuple[dict[str, pd.DataFrame], ColumnTransformer]:
    """Return the encoded splits and an encoder fitted only on training rows."""
    data = pd.read_csv(input_csv).drop_duplicates()
    sales = data.loc[:, ["date", *FEATURES, TARGET]].copy()
    numeric_and_target = NUMERIC_FEATURES + [TARGET]
    sales[numeric_and_target] = sales[numeric_and_target].apply(pd.to_numeric, errors="raise")
    sales = sales.loc[sales[TARGET].gt(0)].copy()
    sales["date"] = pd.to_datetime(sales["date"], errors="raise").dt.normalize()
    if sales.isna().any().any() or not np.isfinite(sales[numeric_and_target].to_numpy()).all():
        raise ValueError("Positive-price rows must have a sale date and finite, complete features.")
    sales = sales.sort_values("date", kind="stable")

    days = sales["date"].drop_duplicates().reset_index(drop=True)
    train_end = len(days) * 70 // 100
    validation_end = len(days) * 85 // 100
    if not 0 < train_end < validation_end < len(days):
        raise ValueError("The dataset needs enough sale dates for three nonempty splits.")

    validation_start = days.iloc[train_end]
    test_start = days.iloc[validation_end]
    dates = sales["date"]
    splits = {
        "train": sales.loc[dates < validation_start],
        "validation": sales.loc[dates.ge(validation_start) & dates.lt(test_start)],
        "test": sales.loc[dates >= test_start],
    }

    encoder = ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "location",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.int8),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    encoder.fit(splits["train"][FEATURES])

    datasets = {
        name: encoder.transform(rows[FEATURES]).assign(price=rows[TARGET])
        for name, rows in splits.items()
    }
    return datasets, encoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Raw house-price CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Output directory")
    args = parser.parse_args()

    datasets, encoder = preprocess(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".preprocess-", dir=args.output_dir.parent) as staging_path:
        staging = Path(staging_path)
        for name, rows in datasets.items():
            rows.to_csv(staging / f"{name}.csv", index=False, lineterminator="\n")
        joblib.dump(encoder, staging / "encoder.joblib", compress=3)

        for path in staging.iterdir():
            path.replace(args.output_dir / path.name)

    for name, rows in datasets.items():
        print(f"{name}: {len(rows)} rows, {len(rows.columns) - 1} features")
    print(f"Saved the datasets and encoder to {args.output_dir}")


if __name__ == "__main__":
    main()
