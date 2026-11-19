---
title: Introduction to Apache Spark - Distributed Data Processing and MLlib
description: Learn how Spark's DataFrame API and MLlib pipelines let you prepare data and train models on datasets too large for a single machine.
---

Apache Spark is a distributed data processing engine. It splits data into partitions spread across a cluster, runs transformations on them in parallel, and handles scheduling and fault recovery. In machine learning, it is mostly used for large-scale feature engineering and for training classical models on data that does not fit in one machine's memory.

## DataFrames and Lazy Evaluation

PySpark's DataFrame API resembles pandas, but operations are **lazy**: transformations only build a query plan, and nothing runs until an action such as `count()`, `show()`, or `write` is called. This lets Spark's optimizer reorder and prune the work before executing it.

```python
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("features").getOrCreate()

events = spark.read.parquet("s3://bucket/events/")
features = (
    events
    .filter(F.col("amount") > 0)
    .groupBy("user_id")
    .agg(F.count("*").alias("n_events"), F.avg("amount").alias("avg_amount"))
)
features.write.mode("overwrite").parquet("s3://bucket/features/")
```

## MLlib Pipelines

MLlib offers distributed implementations of common algorithms (linear and logistic regression, tree ensembles, k-means, ALS recommendations) and a `Pipeline` abstraction that chains feature transformers with an estimator.

```python
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression

assembler = VectorAssembler(inputCols=["n_events", "avg_amount"], outputCol="features")
lr = LogisticRegression(featuresCol="features", labelCol="label")
model = Pipeline(stages=[assembler, lr]).fit(train_df)
predictions = model.transform(test_df)
```

## Practical Considerations

- **Shuffles are the main cost.** Joins and groupBys move data across the network. Reduce them by filtering early, broadcasting small tables with `F.broadcast`, and choosing sensible partitioning.
- **Avoid Python UDFs where possible.** Built-in functions run inside the JVM, while row-at-a-time Python UDFs pay serialization overhead. Pandas UDFs (Arrow-based) are a faster alternative.
- **Don't use Spark for small data.** Cluster startup and coordination overhead make it slower than pandas or [DuckDB](introduction-to-duckdb) on datasets that fit in memory.

## Where It Fits

Spark is rarely the tool for training deep neural networks, which usually use GPU frameworks. Instead, it commonly sits upstream, producing training datasets and features at scale, and downstream, running batch inference by applying a trained model across a huge table. It pairs naturally with orchestrators like [Apache Airflow](introduction-to-apache-airflow).
