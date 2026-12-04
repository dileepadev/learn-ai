---
title: Introduction to FLAML - Fast, Cost-Aware AutoML and Hyperparameter Tuning
description: Learn how FLAML searches for good models and hyperparameters under a fixed time or compute budget by favoring cheap configurations first.
---

FLAML (Fast and Lightweight AutoML) is a library from Microsoft Research for automated machine learning and hyperparameter tuning. Its defining idea is **cost-frugal optimization**: rather than treating every trial as equally expensive, it starts with cheap configurations (small models, few trees) and moves to costlier ones only when the evidence suggests it is worthwhile. This makes it effective when you have a limited time or compute budget.

## AutoML in a Few Lines

```python
from flaml import AutoML

automl = AutoML()
automl.fit(
    X_train, y_train,
    task="classification",
    metric="roc_auc",
    time_budget=120,                       # seconds
    estimator_list=["lgbm", "xgboost", "rf"],
)

print(automl.best_estimator, automl.best_config)
predictions = automl.predict(X_test)
```

You specify the task and a time budget, and FLAML chooses learners and hyperparameters, returning a fitted model you can use for prediction or export. Supported tasks include classification, regression, time series forecasting, ranking, and some NLP tasks.

## Tuning Your Own Function

Beyond AutoML over its built-in learners, FLAML can tune hyperparameters of an arbitrary function, such as a training routine or an LLM pipeline.

```python
from flaml import tune

def evaluate(config):
    score = train_and_validate(lr=config["lr"], depth=config["depth"])
    return {"score": score}

analysis = tune.run(
    evaluate,
    config={"lr": tune.loguniform(1e-4, 1e-1), "depth": tune.randint(2, 12)},
    metric="score", mode="max",
    time_budget_s=60, num_samples=-1,
)
print(analysis.best_config)
```

Declaring the search space with sensible distributions (log-uniform for learning rates, for example) matters as much as the algorithm.

## Strengths

- **Low overhead**: it is lightweight to install and run, and good at finding a decent model fast.
- **Budget-awareness**: results improve smoothly with more time, and short budgets still give useful answers.
- **Flexibility**: usable with scikit-learn style estimators, and integrates with Ray Tune for distributed search.
- **Also used in LLM tooling**: it has been used for tuning inference parameters and as a foundation in multi-agent research frameworks.

## Cautions

Automated search can overfit your validation split when you run many trials, so keep an untouched test set. Pass a proper cross-validation or holdout strategy for small datasets, and set a time-aware split for temporal data. For heavyweight, ensemble-based AutoML see [AutoGluon](introduction-to-autogluon), and for general-purpose, flexible tuning with pruning and visualization see [Optuna](introduction-to-optuna).
