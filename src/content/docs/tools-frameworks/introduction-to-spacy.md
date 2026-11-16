---
title: Introduction to spaCy - Industrial-Strength NLP Pipelines
description: Learn how spaCy's pipeline architecture, rule-based matchers, and trainable components provide fast, production-oriented natural language processing.
---

spaCy is a Python library for building production NLP systems. Rather than being a research toolkit with many interchangeable algorithms, it ships opinionated, fast components for tokenization, tagging, parsing, named entity recognition, and text classification, organized as a configurable pipeline.

## The Pipeline Model

Text passes through a sequence of components, and each one adds annotations to a shared `Doc` object.

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is opening a new office in Berlin next year.")

for token in doc:
    print(token.text, token.pos_, token.dep_)

for ent in doc.ents:
    print(ent.text, ent.label_)   # e.g. Apple ORG, Berlin GPE
```

You can inspect and modify the pipeline with `nlp.pipe_names`, disable components you do not need for speed, or add your own with the `@Language.component` decorator.

## Rule-Based Matching

spaCy's `Matcher` and `PhraseMatcher` find patterns over tokens and their attributes (lemma, part of speech, shape), which is often the quickest way to extract structured information when you can write the rule.

```python
from spacy.matcher import Matcher

matcher = Matcher(nlp.vocab)
matcher.add("MONEY_AMOUNT", [[{"LIKE_NUM": True}, {"LOWER": {"IN": ["usd", "dollars", "eur"]}}]])
matches = matcher(doc)
```

Rules and statistical models combine well: a model proposes entities, and rules add domain-specific ones or fix known errors.

## Training and Configuration

Training is driven by a config file (`config.cfg`) that declares the pipeline, the model architecture of each component, and the hyperparameters, so experiments are reproducible and diff-able.

```bash
python -m spacy init config config.cfg --lang en --pipeline ner
python -m spacy train config.cfg --output ./model --paths.train train.spacy --paths.dev dev.spacy
```

Training data is stored in the binary `.spacy` format, built from annotated `Doc` objects with `DocBin`. The `spacy-transformers` package lets a pipeline use a transformer such as BERT as its shared embedding layer for higher accuracy at higher compute cost.

## When to Use spaCy

spaCy suits high-throughput text processing, information extraction, and preprocessing in front of an LLM or search system. Use `nlp.pipe(texts, batch_size=...)` for efficient batch processing. For generative tasks or open-ended understanding, LLMs are a better fit, and spaCy is often still valuable as a fast, deterministic, cheap first stage.
