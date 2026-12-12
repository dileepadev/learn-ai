---
title: Handling Missing Data - Deletion, Imputation, and Missingness Indicators
description: Learn why values go missing, when it is safe to drop rows, and how to choose between simple imputation, model-based imputation, and models that accept gaps.
---

Real datasets have gaps: skipped survey questions, broken sensors, fields added last year. How you treat them can change the result, so the first question is not how to fill a gap but **why it is there**.

## Three Reasons Data Goes Missing

- **Missing completely at random (MCAR)**: the gap has nothing to do with any value, such as a sample dropped in the lab.
- **Missing at random (MAR)**: the gap depends on other values you do have. For example, younger people skip a question more often, and you know their age.
- **Missing not at random (MNAR)**: the gap depends on the missing value itself, such as people with high incomes refusing to state their income.

You can't prove from the data alone which one applies, so knowledge of how the data was collected matters. MNAR is the hardest case, since no standard filling method corrects for it.

## Options

**Delete rows or columns.** This is reasonable when few rows are affected and the gaps look random. Otherwise it can remove a particular group from the data and bias the result.

**Fill with a simple value.** The median for numbers and the most common value for categories are quick and often good enough for prediction. The cost is that the column becomes less varied than it really is, and its links with other columns get weaker.

**Predict the missing value.** Nearest-neighbour or iterative imputation uses the other columns. It keeps relationships better, but takes longer and can produce impossible values.

**Use a model that accepts gaps.** Some gradient-boosted tree libraries, including XGBoost and LightGBM, learn which branch a missing value should follow.

## Keep the Fact That It Was Missing

A gap can carry information in itself: a test that was never ordered suggests that the doctor was not worried. Adding an indicator column preserves that.

```python
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

X = np.array([[25, 3.1], [40, np.nan], [31, 2.7], [np.nan, 4.0]])
y = np.array([0, 1, 0, 1])

imputer = SimpleImputer(strategy="median", add_indicator=True)
print(imputer.fit_transform(X))   # two filled columns, then two indicator columns

model = make_pipeline(imputer, LogisticRegression())
model.fit(X, y)
```

Keeping the imputer inside the pipeline means it learns its medians from the training data only, which avoids [data leakage](data-leakage).

## Common Mistakes

- **Hidden gaps.** Values such as 0, -999, or "N/A" may really mean "missing". Convert them first.
- **Filling before splitting** the data into training and test sets.
- **Filling the target.** Rows with no label should normally be left out of supervised training.
- **Treating filled values as real** in a statistical analysis. Multiple imputation, which fills the data several times and combines the results, keeps the uncertainty visible.

## A Sensible Order of Work

Count the gaps per column and per group, ask why they exist, and start with a median or most-common fill plus an indicator column. Move to a more complex method only if it improves results on validation data.

## Related Topics

See [feature engineering techniques](feature-engineering-techniques) for the wider preparation process and [gradient-boosted trees](gradient-boosted-trees) for models that can work with gaps directly.
