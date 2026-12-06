from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/online_retail_II.xlsx"
OUTPUT_DIR = ROOT / "data/processed"
HORIZON = pd.Timedelta(days=30)
SERVICE_CODES = {"POST", "DOT", "M", "D", "B", "BANK CHARGES"}
EXPECTED_ROWS = 1_044_848

SPLIT_DATES = {
    "train": pd.date_range("2010-06-01", "2011-05-01", freq="MS"),
    "validation": pd.date_range("2011-06-01", "2011-08-01", freq="MS"),
    "test": pd.date_range("2011-09-01", "2011-11-01", freq="MS"),
}

FEATURE_COLUMNS = [
    "recency_days",
    "customer_age_days",
    "total_orders",
    "total_purchase_days",
    "total_gross_value",
    "avg_order_value",
    "avg_days_between_purchases",
    "frequency_30d",
    "frequency_90d",
    "purchase_days_90d",
    "monetary_30d",
    "monetary_90d",
    "unique_products_90d",
    "quantity_90d",
]


def merge_periods(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    if not first.dtypes.equals(second.dtypes):
        raise ValueError("sheet schemas do not match")

    first, second = first.copy(), second.copy()
    for frame in (first, second):
        frame["Invoice"] = frame["Invoice"].astype(str)
        frame["StockCode"] = frame["StockCode"].astype(str)

    common = set(first["Invoice"]) & set(second["Invoice"])
    columns = first.columns.tolist()
    counts = []
    for frame, name in ((first, "first_count"), (second, "second_count")):
        overlap = frame.loc[frame["Invoice"].isin(common)]
        counts.append(
            overlap.groupby(columns, dropna=False, sort=False)
            .size().rename(name).reset_index()
        )
    comparison = counts[0].merge(
        counts[1], on=columns, how="outer", validate="one_to_one", sort=False
    )
    if not comparison["first_count"].fillna(0).eq(
        comparison["second_count"].fillna(0)
    ).all():
        raise ValueError("overlapping invoices contain different records")

    return pd.concat(
        [first, second.loc[~second["Invoice"].isin(common)]],
        ignore_index=True,
    )


def load_transactions() -> pd.DataFrame:
    with pd.ExcelFile(DATA_PATH) as excel:
        first = pd.read_excel(excel, sheet_name="Year 2009-2010")
        second = pd.read_excel(excel, sheet_name="Year 2010-2011")
    transactions = merge_periods(first, second)
    if len(transactions) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} rows, got {len(transactions)}")
    return transactions


def get_valid_purchases(df: pd.DataFrame) -> pd.DataFrame:
    mask = (
        df["Customer ID"].notna()
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & ~df["Invoice"].astype(str).str.startswith("C")
        & ~df["StockCode"].astype(str).isin(SERVICE_CODES)
    )
    valid = df.loc[mask].rename(columns={
        "Customer ID": "customer_id", "Invoice": "invoice",
        "InvoiceDate": "invoice_date", "StockCode": "stock_code",
        "Quantity": "quantity", "Price": "price",
    }).copy()
    valid["customer_id"] = valid["customer_id"].astype("int64")
    valid["purchase_date"] = valid["invoice_date"].dt.normalize()
    valid["gross_value"] = valid["quantity"] * valid["price"]
    return valid[["customer_id", "invoice", "purchase_date", "stock_code",
                  "quantity", "gross_value"]]


def build_snapshot(purchases: pd.DataFrame, cutoff: pd.Timestamp,
                   split: str, observed_until: pd.Timestamp) -> pd.DataFrame:
    label_end = cutoff + HORIZON
    if label_end > observed_until:
        raise ValueError(f"incomplete target window for {cutoff.date()}")

    history = purchases.loc[purchases["purchase_date"] < cutoff]
    grouped = history.groupby("customer_id", sort=False)
    features = grouped.agg(
        first_purchase=("purchase_date", "min"),
        last_purchase=("purchase_date", "max"),
        total_orders=("invoice", "nunique"),
        total_purchase_days=("purchase_date", "nunique"),
        total_gross_value=("gross_value", "sum"),
    )
    features["recency_days"] = (cutoff - features["last_purchase"]).dt.days
    features["customer_age_days"] = (cutoff - features["first_purchase"]).dt.days
    features["avg_order_value"] = features["total_gross_value"] / features["total_orders"]
    span = (features["last_purchase"] - features["first_purchase"]).dt.days
    features["avg_days_between_purchases"] = span / (
        features["total_purchase_days"] - 1
    ).replace(0, float("nan"))

    for days in (30, 90):
        recent = history.loc[history["purchase_date"] >= cutoff - pd.Timedelta(days=days)]
        recent_group = recent.groupby("customer_id", sort=False)
        metrics = {
            f"frequency_{days}d": ("invoice", "nunique"),
            f"monetary_{days}d": ("gross_value", "sum"),
        }
        if days == 90:
            metrics.update({
                "purchase_days_90d": ("purchase_date", "nunique"),
                "unique_products_90d": ("stock_code", "nunique"),
                "quantity_90d": ("quantity", "sum"),
            })
        recent_features = recent_group.agg(**metrics)
        features = features.join(recent_features, how="left")
        features[list(metrics)] = features[list(metrics)].fillna(0)

    future = purchases.loc[
        purchases["purchase_date"].ge(cutoff)
        & purchases["purchase_date"].lt(label_end), "customer_id"
    ]
    features["target"] = features.index.isin(future).astype("int8")
    features["snapshot_date"] = cutoff
    features["split"] = split
    return features.reset_index()[["customer_id", "snapshot_date", "split",
                                  *FEATURE_COLUMNS, "target"]]


def build_dataset(purchases: pd.DataFrame, observed_until: pd.Timestamp) -> pd.DataFrame:
    parts = []
    previous_last_label_end = None
    for split, dates in SPLIT_DATES.items():
        if previous_last_label_end is not None and dates.min() < previous_last_label_end:
            raise ValueError("target windows cross split boundaries")
        for cutoff in dates:
            snapshot = build_snapshot(purchases, cutoff, split, observed_until)
            if snapshot.empty:
                raise ValueError(f"empty snapshot: {cutoff.date()}")
            print(f"{split:10} {cutoff.date()} | rows: {len(snapshot):5d} | "
                  f"positive: {snapshot['target'].mean():.2%}")
            parts.append(snapshot)
        previous_last_label_end = dates.max() + HORIZON
    dataset = pd.concat(parts, ignore_index=True)
    if dataset.duplicated(["customer_id", "snapshot_date"]).any():
        raise ValueError("duplicate customer snapshots")
    if not dataset.groupby("split")["target"].nunique().eq(2).all():
        raise ValueError("at least one split does not contain both classes")
    if not dataset["recency_days"].ge(1).all():
        raise ValueError("invalid history cutoff")
    return dataset


def main() -> None:
    transactions = load_transactions()
    print("combined rows:", len(transactions))
    observed_until = transactions["InvoiceDate"].max().normalize()
    purchases = get_valid_purchases(transactions)
    print("valid product rows:", len(purchases))
    print("unique customers:", purchases["customer_id"].nunique())
    del transactions

    dataset = build_dataset(purchases, observed_until)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "ml_dataset.parquet"
    dataset.to_parquet(path, index=False)
    print("\n--- dataset summary ---")
    print(dataset.groupby("split")["target"].agg(rows="size", positives="sum", positive_rate="mean"))
    print("\nmissing feature values:")
    print(dataset[FEATURE_COLUMNS].isna().sum())
    print("dataset shape:", dataset.shape)
    print("saved:", path)


if __name__ == "__main__":
    main()
