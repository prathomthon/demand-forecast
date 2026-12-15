"""Synthetic monthly sales data for 20 SKUs with a New Year peak.

Why synthetic? Public retail datasets rarely have 20 clean SKUs with
5+ years of monthly history, and a generator lets us know the "true"
pattern, so we can check whether the forecast model recovers it.
"""
import numpy as np
import pandas as pd

CATEGORIES = {
    "Gift Set":     {"peak": 1.10, "noise": 0.12, "n": 4},  # very strong New Year peak
    "Snacks":       {"peak": 0.55, "noise": 0.10, "n": 4},
    "Beverages":    {"peak": 0.45, "noise": 0.09, "n": 4},
    "Personal Care":{"peak": 0.25, "noise": 0.08, "n": 4},
    "Household":    {"peak": 0.10, "noise": 0.07, "n": 4},  # almost flat staple
}

# Shape of the seasonal effect by calendar month (1 = Jan ... 12 = Dec).
# Demand builds from November, peaks in December, stays high in January,
# then dips in February after the holidays.
NEW_YEAR_SHAPE = np.array([0.80, -0.25, -0.10, 0.0, -0.05, -0.10,
                           -0.10, -0.05, 0.0, 0.10, 0.40, 1.00])


def generate_sales(start="2021-01-01", end="2026-11-01", seed=42) -> pd.DataFrame:
    """Return long-format DataFrame: month, sku, category, units, unit_cost, unit_price."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(start, end, freq="MS")
    t = np.arange(len(months))
    month_idx = months.month.values - 1

    rows = []
    sku_no = 1
    for cat, p in CATEGORIES.items():
        for _ in range(p["n"]):
            base = rng.uniform(300, 2500)                 # average units / month
            growth = rng.uniform(-0.04, 0.15)             # yearly growth rate
            peak = p["peak"] * rng.uniform(0.8, 1.2)      # SKU-specific peak strength
            trend = base * (1 + growth) ** (t / 12)
            season = 1 + peak * NEW_YEAR_SHAPE[month_idx]
            noise = rng.lognormal(0, p["noise"], len(t))
            promo = np.where(rng.random(len(t)) < 0.04, rng.uniform(1.2, 1.5, len(t)), 1.0)
            units = np.round(trend * season * noise * promo).clip(min=0).astype(int)

            cost = round(rng.uniform(40, 400), 0)
            price = round(cost * rng.uniform(1.35, 1.9), 0)
            sku = f"SKU-{sku_no:02d}"
            for m, u in zip(months, units):
                rows.append((m, sku, cat, u, cost, price))
            sku_no += 1

    return pd.DataFrame(rows, columns=["month", "sku", "category", "units", "unit_cost", "unit_price"])


if __name__ == "__main__":
    df = generate_sales()
    df.to_csv("data/sales_monthly.csv", index=False)
    print(df.head(), df.shape)
