---
title: Introduction to Hydra - Composable Configuration for ML Experiments
description: Learn how Hydra composes YAML configurations, overrides values from the command line, and runs parameter sweeps while keeping a record of each run's settings.
---

Hydra is an open-source configuration framework from Meta, widely used in research and ML code. Experiments involve many knobs: model architecture, optimizer, learning rate, dataset paths, and more. Hard-coding them or growing an argparse list that nobody can keep straight does not scale. Hydra lets you organize them as composable YAML files and override anything at launch time.

## Basic Structure

```text
conf/
  config.yaml
  model/
    resnet.yaml
    vit.yaml
  optimizer/
    sgd.yaml
    adam.yaml
```

```yaml
# conf/config.yaml
defaults:
  - model: resnet
  - optimizer: adam
  - _self_

seed: 42
epochs: 20
```

```python
import hydra
from omegaconf import DictConfig, OmegaConf

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    train(cfg)

if __name__ == "__main__":
    main()
```

## Overriding From the Command Line

```bash
python train.py model=vit optimizer.lr=0.0003 epochs=50
```

You can swap whole config groups (`model=vit`) or change a single value (`optimizer.lr=0.0003`) without editing files. Each run writes its resolved configuration to an output directory (by default timestamped), so you always know which settings produced a result.

## Multirun Sweeps

```bash
python train.py -m optimizer.lr=0.001,0.0001 model=resnet,vit
```

The `-m` flag launches one run for every combination, here four. Launcher plugins can send these jobs to a cluster, and sweeper plugins integrate with tools such as [Optuna](introduction-to-optuna) for smarter search.

## Useful Features

- **Structured configs**: define configuration as Python dataclasses for type checking and validation.
- **Interpolation**: reference other values with `${...}` so that settings stay consistent.
- **Instantiation**: `hydra.utils.instantiate` builds objects from a config that names a `_target_` class, which lets you swap implementations by editing YAML.

## Cautions

Hydra changes the working directory of each run by default in some versions and configurations, which can break relative paths, so use `hydra.utils.to_absolute_path` or the configured output paths. Config composition can become hard to follow when overused, so keep the defaults list simple. Combine it with [DVC](introduction-to-dvc) or [MLflow](introduction-to-mlflow) to track which config produced which result.
