---
title: Introduction to AutoGluon - AutoML Through Stacked Ensembles
description: Learn how AutoGluon trains and ensembles many models automatically for tabular, time series, and multimodal problems with just a few lines of code.
---

AutoGluon is an open-source AutoML toolkit, developed by Amazon, that aims to deliver strong models with minimal code. Its approach differs from many AutoML tools: instead of spending its budget searching for a single best model and its hyperparameters, it trains a diverse set of models and combines them with **ensembling**, which is robustly effective.

## Tabular Prediction in a Few Lines

```python
from autogluon.tabular import TabularDataset, TabularPredictor

train = TabularDataset("train.csv")
test = TabularDataset("test.csv")

predictor = TabularPredictor(label="churned", eval_metric="roc_auc").fit(
    train, presets="best_quality", time_limit=600
)

print(predictor.leaderboard(test))     # every model's score, plus the final ensemble
predictions = predictor.predict(test)
```

AutoGluon infers column types, handles missing values and categorical features, picks a task type (binary, multiclass, regression), and trains a collection of models such as gradient boosted trees ([LightGBM](introduction-to-lightgbm), [XGBoost](introduction-to-xgboost), [CatBoost](introduction-to-catboost)), random forests, k-nearest neighbors, and neural networks.

## How It Gets Good Results

- **Bagging**: each model type is trained on multiple data folds, which reduces variance and provides out-of-fold predictions.
- **Multi-layer stacking**: later layers learn from earlier models' predictions to correct and combine them.
- **Weighted ensembling** of the final layer.
- **Presets** that trade quality for speed, from fast prototypes to maximum accuracy with longer runs.

## Other Modules

AutoGluon also includes time series forecasting (with statistical, deep learning, and pretrained foundation models) and multimodal learning that combines images, text, and tabular columns, through similar APIs.

## Practical Guidance

- **Use it as a strong baseline.** It quickly shows what is achievable, which helps decide whether more manual work is worth it.
- **Mind the cost.** The best presets train many models, which gives large artifacts and slower inference. Options such as model distillation or refitting on a subset of models can reduce serving cost.
- **Hold out real test data.** Do not evaluate on data the predictor used for tuning or stacking, and be careful about leakage in the features you provide.
- **Inspect the results.** Feature importance and the leaderboard help you understand what drives predictions, but ensembles of many models are harder to explain than a single model.

For a lighter, cost-aware alternative see [FLAML](introduction-to-flaml), and for managing the experiments around it see [MLflow](introduction-to-mlflow).
