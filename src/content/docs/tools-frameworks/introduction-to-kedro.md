---
title: Introduction to Kedro - Structuring Reproducible Data Science Pipelines
description: Learn how Kedro's project template, Data Catalog, and node-and-pipeline model bring software engineering discipline to data science code.
---

Kedro is an open-source Python framework for building maintainable data and ML pipelines. Data science work often begins in notebooks and grows into tangled scripts with hard-coded paths and no clear order of execution. Kedro applies software engineering conventions: a standard project layout, separation of code from configuration, and pipelines made of small, testable functions.

## Core Concepts

- **Nodes**: plain Python functions wrapped with their named inputs and outputs.
- **Pipelines**: collections of nodes. Kedro infers execution order from the dependencies between the names, so you do not manually sequence steps.
- **Data Catalog**: a registry, defined in YAML, that maps dataset names to storage locations and formats. Code refers to names, never to file paths.
- **Configuration**: environment-specific parameters and credentials kept out of the code, with separate settings for local and production.

## A Small Pipeline

```python
from kedro.pipeline import node, pipeline

def clean(raw):
    return raw.dropna()

def split(clean_data, params):
    ...

data_pipeline = pipeline([
    node(clean, inputs="raw_transactions", outputs="clean_transactions"),
    node(split, inputs=["clean_transactions", "params:split"], outputs=["train", "test"]),
])
```

```yaml
# conf/base/catalog.yml
raw_transactions:
  type: pandas.CSVDataset
  filepath: data/01_raw/transactions.csv

train:
  type: pandas.ParquetDataset
  filepath: data/05_model_input/train.parquet
```

Run everything with `kedro run`, or part of it with options such as `--pipeline` or `--nodes`. Changing where data lives, for example from local files to cloud storage, means editing the catalog, not the functions.

## Benefits

- **Reproducibility and onboarding**: every project has the same layout, so people can navigate unfamiliar code quickly.
- **Testability**: nodes are pure functions that can be unit tested without the rest of the pipeline.
- **Visualization**: Kedro-Viz renders the pipeline as an interactive graph of datasets and nodes.
- **Deployment paths**: pipelines can be packaged and converted for orchestrators such as [Apache Airflow](introduction-to-apache-airflow), [Prefect](introduction-to-prefect), or Kubeflow.

## How It Compares

Kedro is about structuring code and data flow, not scheduling or running on a cluster, so it complements an orchestrator instead of replacing one. Related tools with different emphases include [ZenML](introduction-to-zenml), [Metaflow](introduction-to-metaflow), and [Dagster](introduction-to-dagster). Kedro's conventions require some upfront discipline, which pays off as a project and team grow, but may be heavy for a one-off analysis.
