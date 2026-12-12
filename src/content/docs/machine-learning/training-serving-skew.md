---
title: Training-Serving Skew - When Production Data Does Not Match Training Data
description: Learn how differences between training and serving code, data, and timing hurt a deployed model, and how to detect and prevent them.
---

A model can pass every offline test and still perform badly from its first day in production. When the inputs it receives there are prepared differently from the inputs it was trained on, the cause is **training-serving skew**.

## Where It Comes From

**Different code.** Training features are built in a batch job with SQL or pandas, and serving features are rebuilt in another language by another team. Small differences in rounding, time zones, text cleaning, or default values add up.

**Different data sources.** Training reads a cleaned warehouse table, while serving reads a live database in which some fields are empty or arrive late.

**Different timing.** A feature such as "orders in the last 7 days" is computed at midnight for training and at the time of the request in production.

**Feedback.** The model influences the data it will be trained on next. A recommender only collects clicks on the items it chose to show.

## Skew Is Not Drift

**Drift** means the world changes after deployment, so performance falls over time. **Skew** is a mismatch in the system itself, and it is usually there from the first request. The difference matters because retraining can help with drift, but it does not fix a bug in the serving code.

## Detecting It

The most direct test is to run the same raw records through both paths and compare the results.

```python
import math

def find_skew(records, train_features, serve_features, tolerance=1e-6):
    problems = []
    for record in records:
        offline, online = train_features(record), serve_features(record)
        for name in offline.keys() | online.keys():
            a, b = offline.get(name), online.get(name)
            same = a == b or (
                isinstance(a, float) and isinstance(b, float)
                and math.isclose(a, b, abs_tol=tolerance)
            )
            if not same:
                problems.append((record["id"], name, a, b))
    return problems

train = lambda r: {"spend": round(r["spend"], 2), "country": r["country"].upper()}
serve = lambda r: {"spend": round(r["spend"], 2), "country": r["country"]}
print(find_skew([{"id": 1, "spend": 9.999, "country": "lk"}], train, serve))
# [(1, 'country', 'LK', 'lk')]
```

In production, also log the features that were actually used for each prediction and compare their distributions with the training data: averages, ranges, share of missing values, and new categories.

## Preventing It

- **Use the same feature code** in both places, as a shared library or a saved preprocessing pipeline shipped with the model.
- **Log features at serving time** and train on those logs. The training data then contains exactly what the model saw.
- **Use a feature store** when many models share features, so that offline and online values come from one definition.
- **Build training data as of the event time**, so that each row holds only what was known at that moment.
- **Validate inputs** when serving: types, ranges, and required fields.
- **Release gradually.** A shadow deployment or a small share of traffic shows skew before it affects everyone.

## Related Topics

See [feature stores](feature-stores) and [model deployment and serving](model-deployment-and-serving) for the infrastructure, [distribution shift](distribution-shift) for changes in the world, and [data leakage](data-leakage) for another gap between offline and live results.
