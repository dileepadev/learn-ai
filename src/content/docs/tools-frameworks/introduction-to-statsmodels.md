---
title: Introduction to statsmodels - Statistical Modeling and Inference in Python
description: Learn how statsmodels provides regression, generalized linear models, and time series models that report coefficients, standard errors, and hypothesis tests rather than only predictions.
---

statsmodels is a Python library for classical statistical modeling. Where scikit-learn is built around prediction (fit a model, score it on held-out data), statsmodels is built around **inference**: estimating relationships, quantifying uncertainty, and testing hypotheses about them.

## Regression With Full Diagnostics

The formula interface lets you describe a model in R-style syntax and returns a results object with a detailed summary.

```python
import statsmodels.formula.api as smf

model = smf.ols("price ~ sqft + bedrooms + C(neighborhood)", data=df).fit()
print(model.summary())
```

The summary reports coefficients with standard errors, confidence intervals, p-values, R-squared, and diagnostic statistics. `C(...)` marks a categorical variable that is expanded into dummy columns automatically.

## Model Families

- **Linear models**: ordinary, weighted, and generalized least squares, plus robust regression.
- **Generalized linear models (GLMs)**: logistic, Poisson, Gamma, and other families with chosen link functions.
- **Mixed-effects models**: random intercepts and slopes for grouped or repeated-measures data.
- **Time series**: ARIMA and SARIMAX, exponential smoothing, VAR, and seasonal decomposition.
- **Tests**: t-tests, ANOVA, normality tests, stationarity tests such as augmented Dickey-Fuller, and multiple-comparison corrections.

```python
from statsmodels.tsa.arima.model import ARIMA

fit = ARIMA(series, order=(1, 1, 1)).fit()
forecast = fit.get_forecast(steps=12)
print(forecast.summary_frame())      # mean, standard error, and confidence interval
```

## Why It Matters for ML Practitioners

- **Interpretation**: when stakeholders need to know whether an effect is real and how large it is, coefficients with confidence intervals answer that better than a feature importance chart.
- **Baselines**: a well-specified linear or GLM baseline is often hard to beat on small tabular datasets and shows what the data supports.
- **Experiment analysis**: A/B test analysis, power calculations, and corrections for multiple comparisons live here.

## Cautions

Inference depends on assumptions, such as independent errors, correct functional form, and no strong multicollinearity. Check residual plots and diagnostics instead of trusting p-values alone. A statistically significant coefficient is not evidence of causation, and testing many hypotheses without correction produces false discoveries. For predictive accuracy on larger datasets, [scikit-learn](getting-started-with-scikit-learn) and gradient boosting libraries such as [XGBoost](introduction-to-xgboost) are usually better tools, with statsmodels used alongside them for understanding.
