---
title: Introduction to Albumentations - Fast Image Augmentation for Computer Vision
description: Learn how Albumentations applies synchronized transforms to images, masks, and bounding boxes to improve generalization in vision models.
---

Albumentations is a Python library for image augmentation. Data augmentation creates varied training examples by applying random transformations (flips, crops, color changes, noise), which reduces overfitting and helps models generalize to conditions not present in the original data. Albumentations is popular because it is fast, offers a large collection of transforms, and keeps labels in sync with the image.

## Defining a Pipeline

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

train_transform = A.Compose([
    A.RandomCrop(height=224, width=224),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

augmented = train_transform(image=image)     # image: NumPy array, HxWxC
x = augmented["image"]
```

Each transform has a probability `p`, so every epoch the model sees a different random variant of each image. Images are NumPy arrays, which fits with [OpenCV](introduction-to-opencv) loading.

## Keeping Labels Consistent

The main advantage over generic image libraries is that geometric transforms are applied to the annotations too.

```python
transform = A.Compose(
    [A.HorizontalFlip(p=0.5), A.RandomScale(scale_limit=0.2, p=0.5)],
    bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"]),
)
out = transform(image=image, bboxes=boxes, class_labels=labels)
```

Segmentation masks (`mask=`), keypoints, and bounding boxes are all transformed consistently with the image, which is essential for detection, segmentation, and pose estimation.

## Guidelines for Good Augmentation

- **Match the augmentations to reality.** A horizontal flip is fine for natural photos but wrong for text, and aggressive color shifts can destroy the signal in medical or satellite imagery.
- **Never augment validation or test data**, apart from deterministic resizing and normalization. Evaluating on augmented data muddies your metrics.
- **Check the output visually.** Dump a few augmented samples with their boxes drawn, since silent label mismatches are common.
- **Watch the data loader.** Augmentation runs on the CPU, so use enough worker processes to keep the GPU fed.
- **Fix seeds** where reproducibility matters, noting that multi-worker loaders need careful seeding.

## Alternatives

Frameworks provide their own transforms, such as `torchvision.transforms` v2 and Keras preprocessing layers, which can run on the GPU. Albumentations is often preferred for detection and segmentation tasks and for its breadth of transforms. For the models trained with it, see [timm](introduction-to-timm).
