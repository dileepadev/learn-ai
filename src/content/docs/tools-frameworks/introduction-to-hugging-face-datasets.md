---
title: Introduction to Hugging Face Datasets - Efficient Data Loading and Processing
description: Learn how the Datasets library uses Apache Arrow, memory mapping, batched map operations, and streaming to load and transform large datasets efficiently.
---

The Hugging Face `datasets` library provides a uniform way to download, process, and share datasets for machine learning, covering text, images, audio, and tabular data. It gives access to a very large number of datasets on the Hugging Face Hub with one function call, and provides efficient tools for preparing them for training.

## Loading Data

```python
from datasets import load_dataset

ds = load_dataset("imdb")                       # a DatasetDict with train / test splits
print(ds["train"][0])                           # one example as a dict

local = load_dataset("csv", data_files="data.csv")
parquet = load_dataset("parquet", data_files={"train": "train.parquet"})
```

The same function loads from the Hub, from local files in formats such as CSV, JSON, and Parquet, and from directories of images or audio.

## Why It Handles Large Data Well

Datasets are stored in **Apache Arrow** format and **memory-mapped** from disk, so a dataset much larger than RAM can be used without loading it all into memory, and random access stays fast. Processing results are cached on disk, so re-running a preprocessing step with unchanged code and inputs is nearly instant.

## Transforming Data

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tok(batch["text"], truncation=True, max_length=256)

tokenized = ds.map(tokenize, batched=True, remove_columns=["text"])
split = tokenized["train"].train_test_split(test_size=0.1, seed=42)
tokenized.set_format("torch")        # return PyTorch tensors
```

`map(batched=True)` processes many examples per call, which is much faster than one at a time, and `num_proc` can spread work over multiple processes. Other useful methods include `filter`, `select`, `shuffle`, `sort`, and `concatenate_datasets`.

## Streaming

```python
stream = load_dataset("some/very-large-dataset", split="train", streaming=True)
for example in stream.take(3):
    print(example)
```

With `streaming=True`, examples are fetched lazily as you iterate, so you can start working immediately on terabyte-scale corpora without downloading them first. The trade-off is sequential access: you cannot index at random, and shuffling uses a buffer.

## Sharing and Hygiene

`push_to_hub` uploads a processed dataset, and dataset cards document its origin, intended use, and limitations. Always check each dataset's **license** and terms, and inspect it for quality problems, duplicates, and train-test overlap, since contamination makes evaluations misleading. See [model cards and documentation](model-cards-and-documentation) for the documentation practices that apply to datasets as well. It integrates closely with the rest of the [Hugging Face](introduction-to-hugging-face) ecosystem, and with [Label Studio](introduction-to-label-studio) when you need to annotate your own data.
