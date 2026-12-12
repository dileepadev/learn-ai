---
title: Permutation Importance - Finding Which Features a Model Really Uses
description: Learn how shuffling one feature at a time measures its importance to any model, how to compute it with scikit-learn, and where correlated features mislead it.
---

Permutation importance answers a simple question: **how much worse does the model get if one feature stops being useful?** It works with any model, needs no retraining, and is easy to explain.

## How It Works

1. Measure the model's score on a held-out dataset.
2. Shuffle the values of one feature across rows. This breaks its link with the target but keeps its range of values.
3. Measure the score again. The drop is the importance of that feature.
4. Repeat several times and average, because one shuffle is random.
5. Do the same for every feature.

A large drop means that the model depends on the feature. A drop near zero means that the model hardly uses it, or can get the same information elsewhere.

## Example

```python
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
model = RandomForestRegressor(random_state=0).fit(X_train, y_train)

result = permutation_importance(model, X_test, y_test, n_repeats=20, random_state=0)
for i in result.importances_mean.argsort()[::-1][:5]:
    print(f"{X.columns[i]:>4}  {result.importances_mean[i]:.3f} "
          f"+/- {result.importances_std[i]:.3f}")
```

The spread next to each value matters. If it is as large as the importance itself, the ranking is not reliable.

## Compared with Tree Importance

Tree libraries often report how much each feature reduced impurity during training. That is free to compute, but it is measured on the training data and favours features with many different values, even random ones. Permutation importance on held-out data avoids both problems.

## Where It Misleads

- **Correlated features.** If two columns hold nearly the same information, shuffling one leaves the other in place. Both can look unimportant although the information is vital. Group such features and shuffle them together, or keep one from each group.
- **Unrealistic rows.** Shuffling can create impossible combinations, such as a height of 190 cm for a two-year-old, and the model is then judged on data it would never see.
- **A poor model.** The method explains the model, not the world. A feature that is unimportant to a weak model may matter to a good one.
- **Causation.** High importance does not mean that changing the feature would change the outcome.

## Practical Uses

- Finding features that can be removed to make a model simpler.
- Catching [data leakage](data-leakage): a feature that is far more important than expected deserves a closer look.
- Checking whether a model relies on something it should not, such as a stand-in for a protected characteristic.

Small negative values are normal. They mean that the shuffled version happened to score slightly better, so treat them as zero.

## Related Topics

Permutation importance describes the model as a whole. To explain a single prediction see [Shapley values](shapley-values-and-xai), and for the model used here see [random forests](random-forests).
