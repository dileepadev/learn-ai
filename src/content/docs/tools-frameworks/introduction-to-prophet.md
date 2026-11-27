---
title: Introduction to Prophet - Forecasting Time Series With Trend and Seasonality
description: Learn how Prophet's additive model handles trend changes, multiple seasonalities, and holidays, and how to cross-validate its forecasts.
---

Prophet is an open-source forecasting library originally released by Meta. It fits an **additive model** that decomposes a time series into trend, seasonality, and holiday effects, and was designed so that analysts without deep time series expertise could produce reasonable forecasts and adjust them using domain knowledge.

## The Model

The forecast is modeled as the sum of:

- **Trend**: a piecewise linear (or saturating logistic) curve with automatically detected changepoints where the growth rate shifts.
- **Seasonality**: yearly, weekly, and daily patterns, fitted with Fourier series.
- **Holidays and events**: user-supplied dates with their own effects.
- **Error**: whatever remains.

## Basic Usage

Input is a DataFrame with a date column named `ds` and a numeric column named `y`.

```python
from prophet import Prophet

m = Prophet(yearly_seasonality=True, weekly_seasonality=True)
m.add_country_holidays(country_name="US")
m.fit(df)

future = m.make_future_dataframe(periods=90)    # extend 90 days past the data
forecast = m.predict(future)
forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail()

m.plot_components(forecast)    # trend, seasonality, and holiday effects separately
```

`yhat_lower` and `yhat_upper` give an uncertainty interval, and the component plots make the model easy to explain and sanity-check.

## Tuning and Evaluation

Useful controls include `changepoint_prior_scale` (how flexible the trend is), `seasonality_mode="multiplicative"` for seasonality that grows with the level of the series, `add_regressor` for external variables, and a `cap` column for saturating growth.

Evaluate with time-aware cross-validation, which trains on an initial window and forecasts successive horizons, rather than random splits:

```python
from prophet.diagnostics import cross_validation, performance_metrics

cv = cross_validation(m, initial="730 days", period="90 days", horizon="90 days")
print(performance_metrics(cv)[["horizon", "rmse", "mape"]].head())
```

## When It Works and When It Does Not

Prophet suits business series with strong seasonality, several seasons of history, and known holidays, such as sales, traffic, or demand. It handles missing values and outliers reasonably well. It is less suited to series driven by short-term autocorrelation, to many series that need joint modeling, or to high-frequency data, where ARIMA-family models in [statsmodels](introduction-to-statsmodels), the unified toolkit [sktime](introduction-to-sktime), or gradient boosting with lag features may do better. Always compare it against a simple seasonal-naive baseline before trusting it. See also [time series forecasting](time-series-forecasting).
