"""Build a consistent hypothetical customer history for the demo model."""
import math

import numpy as np
import pandas as pd


def simulate_customer(snapshot_date, recency, span, interval, pattern,
                      orders_per_day, average_check, units_per_order, assortment):
    """Return one raw feature row and the corresponding synthetic daily history.

    span is the interval between the first and most recent purchase days.
    A zero span represents a single purchase day. Recent windows include ages
    1..30 and 1..90, exactly as in build_dataset.py.
    """
    if not (recency >= 1 and span >= 0 and interval >= 1 and pattern > 0
            and orders_per_day >= 1 and average_check > 0
            and units_per_order >= 1 and assortment >= 1):
        raise ValueError("Invalid simulation parameters")
    if span == 0:
        offsets = np.array([0], dtype=int)
    else:
        n = min(span + 1, max(2, math.floor(span / interval + 0.5) + 1))
        # Reserve one calendar day per event, then distribute the remaining
        # days. This guarantees distinct dates and preserves both endpoints.
        offsets = np.arange(n) + np.floor(
            (span - n + 1) * np.linspace(0, 1, n) ** pattern
        ).astype(int)
    ages = recency + offsets
    date = pd.Timestamp(snapshot_date).normalize()
    history = pd.DataFrame({
        "days_ago": ages,
        "purchase_date": date - pd.to_timedelta(ages, unit="D"),
        "orders": orders_per_day,
        "gross_value": orders_per_day * average_check,
        "quantity": orders_per_day * units_per_order,
    }).sort_values("purchase_date").reset_index(drop=True)
    recent30 = history.loc[history.days_ago <= 30]
    recent90 = history.loc[history.days_ago <= 90]
    total_days = len(history)
    quantity90 = int(recent90.quantity.sum())
    # Assume a repeating catalogue, purchased in a cyclic sequence. The
    # distinct product count in a contiguous window is bounded by units.
    row = {
        "customer_id": 1,
        "snapshot_date": date,
        "recency_days": int(recency),
        "customer_age_days": int(recency + span),
        "total_orders": int(history.orders.sum()),
        "total_purchase_days": total_days,
        "total_gross_value": float(history.gross_value.sum()),
        "avg_order_value": float(average_check),
        "avg_days_between_purchases": span / (total_days - 1) if total_days > 1 else np.nan,
        "frequency_30d": int(recent30.orders.sum()),
        "frequency_90d": int(recent90.orders.sum()),
        "purchase_days_90d": len(recent90),
        "monetary_30d": float(recent30.gross_value.sum()),
        "monetary_90d": float(recent90.gross_value.sum()),
        "unique_products_90d": min(int(assortment), quantity90),
        "quantity_90d": quantity90,
    }
    return pd.DataFrame([row]), history
