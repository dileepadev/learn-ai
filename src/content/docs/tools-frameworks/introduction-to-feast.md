---
title: Introduction to Feast - An Open-Source Feature Store
description: Learn how Feast manages feature definitions, point-in-time correct training data, and low-latency online feature serving to keep training and production consistent.
---

Feast (Feature Store) is an open-source feature store. It addresses a recurring production ML problem: the features a model was trained on are computed one way in an offline batch job, then re-implemented differently for real-time serving, and the mismatch (training-serving skew) silently degrades predictions. Feast gives features one definition that serves both paths.

## Core Concepts

- **Entity**: the object features describe, such as a user or driver, identified by a join key.
- **Data source**: where raw feature values live, such as a Parquet file, a warehouse table, or a stream.
- **Feature view**: a named group of features computed from a source for one or more entities.
- **Offline store**: holds historical feature values for building training sets.
- **Online store**: a low-latency key-value store (such as Redis) holding the latest values for serving.

## Defining Features

```python
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

driver = Entity(name="driver", join_keys=["driver_id"])

source = FileSource(
    path="data/driver_stats.parquet",
    timestamp_field="event_timestamp",
)

driver_stats = FeatureView(
    name="driver_stats",
    entities=[driver],
    ttl=timedelta(days=1),
    schema=[
        Field(name="avg_daily_trips", dtype=Int64),
        Field(name="conv_rate", dtype=Float32),
    ],
    source=source,
)
```

Running `feast apply` registers these definitions, and `feast materialize` loads recent values from the offline store into the online store.

## Training and Serving

```python
from feast import FeatureStore

store = FeatureStore(repo_path=".")

# Training: point-in-time correct join against entity rows with timestamps
training_df = store.get_historical_features(
    entity_df=entity_df,   # columns: driver_id, event_timestamp, label
    features=["driver_stats:avg_daily_trips", "driver_stats:conv_rate"],
).to_df()

# Serving: fetch the latest values at request time
online = store.get_online_features(
    features=["driver_stats:avg_daily_trips", "driver_stats:conv_rate"],
    entity_rows=[{"driver_id": 1001}],
).to_dict()
```

**Point-in-time correctness** means each training row only sees feature values that existed at that row's timestamp. Without it, future information leaks into training and offline metrics look better than production results.

## When It Is Worth It

A feature store pays off when several models share features, when you need low-latency lookups, or when skew has already caused incidents. For a single model with batch-only inference, it can be unnecessary overhead. Feast does not compute features itself, so pair it with a processing engine such as [Apache Spark](introduction-to-apache-spark) and an orchestrator such as [Apache Airflow](introduction-to-apache-airflow), and use [Great Expectations](introduction-to-great-expectations) to validate the data feeding it.
