---
title: Introduction to pandas - The Foundation of Data Wrangling in Python
description: Learn how pandas DataFrames, vectorized operations, and groupby workflows underpin data preparation for almost every machine learning project in Python.
---

pandas is the standard Python library for working with tabular data. Before a model is trained, data usually has to be loaded, cleaned, joined, reshaped, and summarized, and pandas is where most of that work happens.

## Core Data Structures

- **Series**: a one-dimensional labeled array, essentially a single column with an index.
- **DataFrame**: a two-dimensional table of Series that share an index, where each column can have a different dtype.

```python
import pandas as pd

df = pd.read_csv("transactions.csv", parse_dates=["created_at"])
df.info()          # dtypes, non-null counts, memory usage
df.describe()      # summary statistics for numeric columns
```

## Typical Cleaning and Feature Workflow

```python
df = (
    df
    .dropna(subset=["amount"])
    .assign(
        amount_usd=lambda d: d["amount"] * d["fx_rate"],
        hour=lambda d: d["created_at"].dt.hour,
    )
    .query("amount_usd > 0")
)

per_user = df.groupby("user_id").agg(
    n_orders=("order_id", "count"),
    total_spend=("amount_usd", "sum"),
    last_seen=("created_at", "max"),
)

features = per_user.merge(users, on="user_id", how="left")
```

Chaining methods like this keeps each step readable and avoids a pile of intermediate variables.

## Habits That Matter for ML Work

- **Prefer vectorized operations over `apply`.** Column arithmetic, `.str` and `.dt` accessors, and `groupby` aggregations run in optimized native code, while row-wise `apply` runs a Python function per row and is often orders of magnitude slower.
- **Use appropriate dtypes.** Converting low-cardinality string columns to `category` and downcasting numerics can cut memory use substantially.
- **Avoid chained assignment.** Writing `df[df.x > 0]["y"] = 1` may modify a copy and silently do nothing. Use `df.loc[df.x > 0, "y"] = 1`, or rely on copy-on-write behavior in recent versions.
- **Guard against leakage.** Compute statistics such as means and encodings on the training split only, then apply them to validation and test data.

## Limits

pandas holds data in memory on a single machine, so very large datasets call for tools like [Polars](introduction-to-polars) or [DuckDB](introduction-to-duckdb), or for distributed engines. Even then, pandas remains the common interchange format that scikit-learn, plotting libraries, and most ML tooling accept directly.
