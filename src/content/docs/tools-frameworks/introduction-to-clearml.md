---
title: Introduction to ClearML - Experiment Tracking, Orchestration, and Data Management
description: Learn how ClearML auto-logs experiments, versions datasets, and runs training jobs on remote workers from a single open-source platform.
---

ClearML is an open-source MLOps platform that combines experiment tracking, dataset versioning, pipeline orchestration, and remote job execution. Its distinguishing feature is how little code it needs to start tracking: adding two lines to an existing training script captures a large amount of information automatically.

## Automatic Tracking

```python
from clearml import Task

task = Task.init(project_name="churn-model", task_name="xgb-baseline")

# the rest of your training script is unchanged
```

After `Task.init`, ClearML hooks into common frameworks (PyTorch, TensorFlow, scikit-learn, Matplotlib, TensorBoard, and others) and records metrics, plots, console output, hyperparameters from argparse, git commit and uncommitted changes, installed packages, and model files. You can add custom values explicitly:

```python
logger = task.get_logger()
logger.report_scalar(title="loss", series="val", value=0.31, iteration=10)
task.connect({"learning_rate": 0.01, "max_depth": 6})   # tracked and editable remotely
```

## Beyond Tracking

- **ClearML Agent**: a worker that pulls queued tasks, rebuilds the recorded environment, and runs them on a GPU box or cluster. You can clone an experiment in the UI, change a hyperparameter, and enqueue it without touching code.
- **Pipelines**: chain tasks into a DAG where each step is a tracked experiment, with caching of steps whose inputs have not changed.
- **Datasets**: version and share datasets with lineage, so a model can be traced back to the exact data it trained on.
- **Hyperparameter optimization**: built-in search that launches many cloned tasks and compares results.

## Deployment Options

You can use the hosted service or self-host the ClearML Server. Self-hosting keeps experiment data and artifacts on your own infrastructure, which matters for regulated or sensitive data, but you then own upgrades, storage, and access control.

## Choosing Between Trackers

ClearML leans toward an all-in-one, infrastructure-aware platform where tracking, scheduling, and data live together. [MLflow](introduction-to-mlflow) is a common lightweight and widely supported alternative focused on tracking and a model registry, while [Weights & Biases](introduction-to-wandb) emphasizes polished visualization and collaboration. The automatic capture is convenient but captures a lot, so review what gets logged (for example, console output and environment details) before pointing it at sensitive data.
