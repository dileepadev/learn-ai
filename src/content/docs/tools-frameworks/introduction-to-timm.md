---
title: Introduction to timm - A Model Zoo for PyTorch Image Models
description: Learn how the timm library provides hundreds of pretrained vision architectures with a uniform API for classification, feature extraction, and fine-tuning.
---

timm (PyTorch Image Models) is a library of image model architectures, pretrained weights, and training utilities, maintained under the Hugging Face organization. It covers the ResNet, EfficientNet, Vision Transformer (ViT), ConvNeXt, Swin, and many more families behind one consistent interface, which makes it the usual starting point for image classification and for choosing a vision backbone.

## Creating and Exploring Models

```python
import timm

print(timm.list_models("*vit*", pretrained=True)[:5])   # search available architectures

model = timm.create_model("resnet50", pretrained=True)
```

`create_model` returns a regular `torch.nn.Module`, so it works with standard PyTorch training loops, [PyTorch Lightning](introduction-to-pytorch-lightning), and Hugging Face tooling.

## Fine-Tuning for Your Classes

Changing the number of output classes replaces the classification head while keeping the pretrained backbone.

```python
model = timm.create_model("convnext_tiny", pretrained=True, num_classes=10)
```

Fine-tuning a pretrained model on a small dataset usually beats training from scratch by a wide margin. A common recipe is to train the new head first at a higher learning rate, then unfreeze the backbone and continue at a much lower rate.

## Matching Preprocessing

Each pretrained model expects specific input size, normalization, and interpolation. timm exposes these so you do not have to guess:

```python
data_config = timm.data.resolve_model_data_config(model)
transform = timm.data.create_transform(**data_config, is_training=False)
```

Using the wrong normalization is a quiet way to lose accuracy, so rely on this config rather than hard-coding ImageNet statistics.

## Backbones for Other Tasks

```python
backbone = timm.create_model("resnet50", pretrained=True, features_only=True)
feature_maps = backbone(images)     # list of feature maps at multiple scales
```

`features_only=True` returns multi-scale features, which is what detection and segmentation heads need. Setting `num_classes=0` yields pooled embeddings, useful for image retrieval and similarity search.

## Practical Notes

- **Check the license and training data** of the specific pretrained weights, since they vary.
- **Compare accuracy against speed and memory.** timm's benchmark tables help choose between, say, a large ViT and a small ConvNeXt for your latency budget.
- **Match resolution.** Fine-tuning at a different image size than the pretraining resolution can help or hurt, and transformer models may need position embedding interpolation, which timm handles for many models.

Pair it with [Albumentations](introduction-to-albumentations) for augmentation and see [Hugging Face](introduction-to-hugging-face) for the wider ecosystem.
