---
title: Data Leakage - Why Models Look Great in Testing and Fail in Production
description: Learn how information from the test set or the future slips into training, how to spot the warning signs, and how pipelines and careful splits prevent it.
---

**Data leakage** happens when a model is trained with information it would not have at the moment of a real prediction. The test score looks excellent, the model ships, and performance collapses. It is one of the most common reasons for results that cannot be repeated.

## Common Forms

- **Target leakage**: a feature is a consequence of the answer. Predicting whether a patient has an infection from "was given antibiotics" works perfectly in old records and is useless at diagnosis time.
- **Preprocessing leakage**: scaling, filling gaps, or selecting features using the whole dataset before splitting it, so the training data carries information about the test set.
- **Time leakage**: training on later records and testing on earlier ones, or building features from events that had not happened yet.
- **Group leakage**: records from the same patient, user, or device appear in both training and test data, so the model recognizes the person instead of learning the pattern.
- **Duplicate leakage**: the same or nearly the same record is in both sets.

## Seeing It Happen

In this example the features are pure noise, so an honest accuracy is about 50%.

```python
import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, size=100)

# Wrong: features are chosen using every row, including the test folds
X_picked = SelectKBest(k=20).fit_transform(X, y)
print(cross_val_score(LogisticRegression(), X_picked, y).mean())

# Right: features are chosen again inside each training fold
model = make_pipeline(SelectKBest(k=20), LogisticRegression())
print(cross_val_score(model, X, y).mean())
```

The first score looks impressive, although there is nothing to learn. The second one is close to chance, which is the truth.

## Warning Signs

- A score that is much better than expected for the difficulty of the problem.
- One feature that is far more important than all the others.
- A large drop between offline testing and live results.
- Results that fall sharply when you split by time or by user.

## How to Prevent It

1. **Split first**, before any step that learns something from the data.
2. **Put preprocessing in a pipeline**, so that each step is fitted on the training part only.
3. **Split the way the model will be used**: by time for forecasts, and by user or patient when it must work for new people.
4. **Ask when each feature becomes known.** If it is recorded after the prediction is needed, remove it.
5. **Remove duplicates** before splitting.
6. **Keep a final test set** that is used once, at the end.

## Related Topics

See [cross-validation techniques](cross-validation-techniques) for grouped and time-based splits, [feature engineering](feature-engineering) for building safe features, and [training-serving skew](training-serving-skew) for another cause of weak production results.
