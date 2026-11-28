---
title: Introduction to sktime - A Unified Framework for Time Series Machine Learning
description: Learn how sktime offers a scikit-learn-style API for forecasting, classification, regression, and clustering on time series, with composable pipelines and proper evaluation.
---

sktime is a Python library that brings a consistent, scikit-learn-like interface to time series tasks. Time series libraries historically each had their own conventions, which made it hard to compare methods or combine them. sktime provides a common API across forecasting, classification, regression, clustering, and anomaly detection, and wraps many algorithms from other libraries behind it.

## Forecasting

```python
from sktime.datasets import load_airline
from sktime.forecasting.naive import NaiveForecaster

y = load_airline()                               # monthly passenger counts
forecaster = NaiveForecaster(strategy="last", sp=12)   # seasonal naive baseline
forecaster.fit(y)
y_pred = forecaster.predict(fh=[1, 2, 3])        # forecasting horizon: next 3 steps
```

The **forecasting horizon** (`fh`) states which future steps to predict. Because every forecaster shares the `fit` and `predict` pattern, swapping a naive baseline for ARIMA, exponential smoothing, Prophet, or a tree-based model is a one-line change.

## Composition

sktime lets you build pipelines from transformers and forecasters, and turn any regression model into a forecaster by creating lag-window features.

```python
from sklearn.ensemble import RandomForestRegressor
from sktime.forecasting.compose import make_reduction

forecaster = make_reduction(RandomForestRegressor(), window_length=24, strategy="recursive")
```

This "reduction" approach lets familiar scikit-learn estimators work on time series, and you can chain it with detrending, deseasonalizing, and other transformations.

## Evaluation Done Correctly

Time series must be validated in temporal order, so sktime provides `evaluate` with splitters such as expanding-window and sliding-window cross-validation, which repeatedly train on the past and test on the next segment. Random k-fold splits leak future information and give misleadingly good scores.

## Other Tasks

sktime also covers time series **classification** and **regression** (for example, ROCKET-style convolutional feature methods and distance-based classifiers), **clustering**, and **annotation** tasks such as change point and anomaly detection, with panel data (many series) as a first-class concept.

## Choosing It

sktime fits best when you want to benchmark many approaches under a common interface, build reproducible pipelines, or work with panels of series. It can wrap [Prophet](introduction-to-prophet) and [statsmodels](introduction-to-statsmodels) models, so you do not have to choose one library. Because it sits on top of many dependencies, install only the extras you need and pin versions. For fundamentals, see [time series forecasting](time-series-forecasting).
