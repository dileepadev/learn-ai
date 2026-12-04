---
title: Introduction to TensorBoard - Visualizing Training Runs
description: Learn how TensorBoard logs and visualizes metrics, histograms, model graphs, embeddings, and profiles to help you understand and debug training.
---

TensorBoard is a visualization dashboard originally built for TensorFlow, and now used widely with PyTorch, JAX, and other frameworks. It reads event files written during training and displays them in a browser, which turns a stream of numbers in a terminal into curves you can compare across runs.

## Logging From PyTorch

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(log_dir="runs/resnet_lr1e-3")

for step, (x, y) in enumerate(loader):
    loss = train_step(x, y)
    writer.add_scalar("loss/train", loss, step)

writer.add_scalar("accuracy/val", val_acc, epoch)
writer.add_histogram("fc.weight", model.fc.weight, epoch)
writer.close()
```

Then launch the dashboard:

```bash
tensorboard --logdir runs
```

Using a separate subdirectory per run (named with the key hyperparameters) lets you overlay runs and compare them directly.

## What You Can See

- **Scalars**: loss and metric curves over steps, with smoothing and comparisons between runs.
- **Histograms and distributions**: how weights, gradients, and activations evolve, which can reveal vanishing or exploding values.
- **Images, text, and audio**: sample inputs, predictions, and generated outputs at checkpoints.
- **Graphs**: the structure of the model's computation graph.
- **Embedding projector**: a visual exploration of high-dimensional embeddings using projections such as PCA and t-SNE.
- **HParams**: a table and parallel-coordinates view relating hyperparameters to metrics.
- **Profiler**: a plugin for finding bottlenecks in input pipelines and GPU utilization.

## Useful Habits

- **Log the gap between training and validation**, not only training loss, to detect overfitting early.
- **Log the learning rate** so you can correlate instabilities with schedule changes.
- **Don't log too often.** Writing every step for huge models slows training and creates large event files, so log at intervals for expensive items such as histograms and images.
- **Name runs meaningfully** so that a month later you can tell what each one was.

## Where It Fits

TensorBoard is local, simple, and free of accounts, which makes it a good default for individual experimentation. It lacks the shared experiment registry, artifact tracking, and collaboration features of hosted or server-based platforms such as [Weights & Biases](introduction-to-wandb), [MLflow](introduction-to-mlflow), or [ClearML](introduction-to-clearml), several of which can ingest TensorBoard logs. It integrates directly with [PyTorch Lightning](introduction-to-pytorch-lightning) and [Keras](introduction-to-keras). If you expose a TensorBoard server, remember it has no built-in authentication, so keep it on a trusted network.
