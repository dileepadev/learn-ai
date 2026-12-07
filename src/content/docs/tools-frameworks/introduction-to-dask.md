---
title: Introduction to Dask - Parallel Computing for Larger-Than-Memory Python
description: Learn how Dask scales pandas- and NumPy-style code across cores and clusters using lazy task graphs, partitions, and a distributed scheduler.
---

Dask is a Python library for parallel and distributed computing. It scales familiar APIs, namely NumPy arrays, pandas DataFrames, and plain Python functions, so that you can work with datasets larger than memory on a laptop or spread work across a cluster, without learning a new programming model.

## Collections

- **Dask DataFrame**: a pandas-like table split into partitions, each of which is a pandas DataFrame.
- **Dask Array**: a NumPy-like array divided into chunks.
- **Dask Delayed and Futures**: wrap arbitrary Python functions to build custom parallel workflows.

```python
import dask.dataframe as dd

df = dd.read_parquet("s3://bucket/events/*.parquet")
result = (
    df[df.amount > 0]
    .groupby("user_id")
    .amount.mean()
)

result.compute()      # nothing runs until here
```

Dask is **lazy**: operations build a graph of tasks, and `.compute()` (or `.persist()`) triggers execution, letting Dask schedule tasks in parallel and process data chunk by chunk so that memory stays bounded.

## Schedulers and the Dashboard

On one machine, Dask uses threads or processes. For clusters, the distributed scheduler coordinates many workers, and runs on Kubernetes, cloud providers, or HPC systems through deployment libraries.

```python
from dask.distributed import Client

client = Client()            # local cluster; pass an address to use a remote one
print(client.dashboard_link) # live view of tasks, memory, and worker activity
```

The dashboard is one of Dask's best features for diagnosing slow computations and memory problems.

## Dask in Machine Learning

- **Data preparation**: scale feature engineering and joins to large tables.
- **dask-ml and integrations**: parallel hyperparameter search and preprocessing, and distributed training support for libraries such as XGBoost and LightGBM.
- **Parallelizing existing code**: wrapping independent function calls with `dask.delayed` to use all cores.

## Practical Tips

- **Choose partition size carefully.** Partitions around 100 MB are a common starting point. Too many tiny partitions create scheduling overhead, and huge ones cause memory pressure.
- **Avoid unnecessary shuffles.** Operations like joins and group-bys on unsorted keys move data between workers and are the main cost.
- **Use columnar formats** such as Parquet, and read only needed columns.
- **Don't use it when data fits in memory.** pandas or [Polars](introduction-to-polars) is faster and simpler for small data, and [DuckDB](introduction-to-duckdb) handles many larger-than-memory analytics on a single machine.

For a JVM-based alternative with a similar purpose see [Apache Spark](introduction-to-apache-spark), and for a more general Python distributed framework see [Ray](introduction-to-ray).
