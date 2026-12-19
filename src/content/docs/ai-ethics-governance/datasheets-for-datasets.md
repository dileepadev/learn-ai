---
title: Datasheets for Datasets - Documenting Where Training Data Comes From
description: Learn what a dataset datasheet should cover, from motivation and collection to limits and maintenance, and how to keep one useful as the data changes.
---

Electronic components come with a datasheet that states what they do and under which conditions they work. Datasets usually came with nothing. The paper "Datasheets for Datasets", by Timnit Gebru and colleagues, proposed closing that gap: **every dataset should come with a document that explains how it was made and what it is suitable for.**

## Why It Matters

Many failures of AI systems start in the data. A face dataset with few dark-skinned people, or a medical dataset from a single hospital, produces models that fail for everyone else. These limits are often known to the people who built the dataset and lost by the time someone else uses it.

## What to Cover

The original proposal groups its questions into seven areas:

| Area | Example questions |
| --- | --- |
| Motivation | Why was the dataset created, by whom, and who paid for it? |
| Composition | What does each record represent? Are there personal or sensitive data? What is missing? |
| Collection | How was the data gathered, and over what period? Did people know and agree? |
| Preprocessing and labelling | What was removed or changed? Who labelled it, and with what instructions? |
| Uses | What is it suitable for, and what should it not be used for? |
| Distribution | Who can get it, and under which licence? |
| Maintenance | Who looks after it, how are errors fixed, and can people ask for removal? |

## A Short Example

```yaml
name: support-tickets-2026
motivation: Train a model that routes customer messages to the right team
composition:
  records: 48000
  languages: {en: 0.91, si: 0.06, ta: 0.03}
  known_gaps: No messages from phone support
collection:
  period: 2026-01 to 2026-06
  consent: Covered by the support privacy notice
preprocessing: Names, emails, and phone numbers removed automatically
labelling: Two reviewers per ticket, third reviewer for disagreements
not_suitable_for: Judging individual customers or employees
owner: data-team
```

Even this much tells a new user that the model will probably be weaker in Sinhala and Tamil, and that phone customers aren't represented at all.

## Datasheets and Model Cards

A datasheet describes the **data**. A model card describes a **trained model**: its performance, intended use, and limits. They complement each other, and a model card should point to the datasheets of the data behind it.

## Making It Work in Practice

- **Write it while building the dataset.** Reasons and exceptions are forgotten within weeks.
- **Be specific about gaps.** "May contain bias" helps nobody. "Only 3% of images were taken at night" does.
- **Keep it next to the data** and under version control, so that both change together.
- **Automate the counts**, such as size, language share, and missing values, and leave judgment to people.
- **Ask for one** when you use someone else's dataset. Missing answers are a useful warning.

## Limits

A datasheet doesn't fix a dataset or make its use fair or lawful. It can also turn into a form filled in without thought. Its value depends on honest answers and on someone reading them before the data is used.

Documentation of training data is also a legal matter in some places. The EU AI Act, for example, sets data governance and technical documentation duties for high-risk systems.

## Related Topics

See [model cards and documentation](../tools-frameworks/model-cards-and-documentation) for the matching document for models, [bias and fairness](bias-and-fairness) for the problems good documentation helps reveal, and the [EU AI Act](eu-ai-act-deep-dive) for legal duties.
