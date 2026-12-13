"""Generate synthetic monthly sales data (3 years).

Synthetic data only — no real business records. Sales follow a known
pattern: upward trend + yearly seasonality (December peak) + noise.

Run:  python generate_data.py
Writes: data/monthly_sales.csv  (36 rows, Jan 2023 – Dec 2025)
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
OUT = Path(__file__).resolve().parent / "data" / "monthly_sales.csv"


def main():
    months = pd.date_range("2023-01-01", periods=36, freq="MS")
    t = np.arange(36)
    month_of_year = months.month

    trend = 150 * t
    seasonality = 2000 * np.sin(2 * np.pi * (month_of_year - 1) / 12)
    holiday = np.where(month_of_year == 12, 3000,
                       np.where(month_of_year == 11, 1500, 0))
    noise = RNG.normal(0, 800, size=36)

    sales = np.round(10_000 + trend + seasonality + holiday + noise, 0)
    sales = np.clip(sales, 1000, None).astype(int)

    df = pd.DataFrame({"month": months.strftime("%Y-%m"), "sales": sales})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(df)} rows, {df['month'].iloc[0]} to "
          f"{df['month'].iloc[-1]})")
    print(f"Sales: mean {df['sales'].mean():,.0f}, min {df['sales'].min():,.0f}, "
          f"max {df['sales'].max():,.0f}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
