from pathlib import Path
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


CANDIDATES = ["has_repeat_purchase", "recency_to_avg_gap", "purchase_days_per_30d"]


def load_model(directory: Path):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    model = CatBoostClassifier().load_model(str(directory / "catboost.cbm"))
    if (metadata["selected_model"] != "cb_extended"
            or model.feature_names_ != metadata["features"]
            or metadata["features"] != metadata["raw_features"] + CANDIDATES):
        raise ValueError("Model and feature metadata do not match.")
    return model, metadata


def prepare_features(frame: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    raw = metadata["raw_features"]
    required = ["customer_id", "snapshot_date", *raw]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("The customer table is empty.")
    data = frame[required].copy()
    # The source dataset uses integer customer IDs.
    ids = pd.to_numeric(data["customer_id"], errors="raise")
    if ids.isna().any() or not np.isfinite(ids).all() or not ids.gt(0).all() or not ids.mod(1).eq(0).all():
        raise ValueError("Customer IDs must be positive integers.")
    data["customer_id"] = ids.astype("int64")
    if data["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs in this snapshot.")
    dates = pd.to_datetime(data["snapshot_date"], errors="raise")
    if dates.isna().any() or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all() or dates.nunique() != 1:
        raise ValueError("Provide exactly one calendar snapshot date, without a time or timezone.")
    data["snapshot_date"] = dates
    for column in raw:
        data[column] = pd.to_numeric(data[column], errors="raise")
    if np.isinf(data[raw].to_numpy(dtype=float)).any():
        raise ValueError("Infinite feature values are not supported.")
    gap = "avg_days_between_purchases"
    if data[[f for f in raw if f != gap]].isna().any().any():
        raise ValueError("Only the average purchase interval may be missing.")
    if data[raw].lt(0).any().any():
        raise ValueError("Historical purchase features must be non-negative.")
    for column in ["recency_days", "customer_age_days", "total_orders", "total_purchase_days", "frequency_30d", "frequency_90d", "purchase_days_90d", "unique_products_90d", "quantity_90d"]:
        if not data[column].mod(1).eq(0).all():
            raise ValueError(f"{column} must contain integer counts.")
    if (data["total_purchase_days"].lt(1).any() or data["recency_days"].lt(1).any()
            or data["customer_age_days"].lt(data["recency_days"]).any()
            or data["total_orders"].lt(data["total_purchase_days"]).any()):
        raise ValueError("Inconsistent customer history counts or dates.")
    repeated = data["total_purchase_days"].gt(1)
    if not data[gap].notna().eq(repeated).all() or not data.loc[repeated, gap].gt(0).all():
        raise ValueError("Average purchase interval must be positive for repeat buyers and missing otherwise.")
    # The same deterministic transformations as the training notebook.
    data["has_repeat_purchase"] = repeated.astype(int)
    data["recency_to_avg_gap"] = data["recency_days"] / data[gap]
    data["purchase_days_per_30d"] = 30 * data["total_purchase_days"] / data["customer_age_days"].clip(lower=30)
    if np.isinf(data[metadata["features"]].to_numpy(dtype=float)).any():
        raise ValueError("Derived feature values are not finite.")
    return data


def rank_customers(frame: pd.DataFrame, model, metadata: dict) -> pd.DataFrame:
    data = prepare_features(frame, metadata)
    data["purchase_probability"] = model.predict_proba(data[metadata["features"]])[:, 1]
    # Reproduce the notebook's tie-breaking independently of input row order.
    data = data.sort_values("customer_id").copy()
    data["_tie"] = np.random.default_rng(metadata["random_seed"]).permutation(len(data))
    data = data.sort_values(["purchase_probability", "_tie"], ascending=[False, True]).drop(columns="_tie").reset_index(drop=True)
    data.insert(0, "rank", np.arange(1, len(data) + 1))
    return data
