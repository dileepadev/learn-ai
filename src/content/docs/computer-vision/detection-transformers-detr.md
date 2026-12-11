---
title: Detection Transformers (DETR) - Object Detection as Set Prediction
description: Learn how DETR uses object queries and one-to-one matching to detect objects without anchors or non-maximum suppression, and how later versions made it faster.
---

Traditional object detectors make thousands of overlapping guesses and then clean them up. **DETR** (Detection Transformer), published in 2020, takes a different approach: it predicts a small, fixed set of objects directly, and it is trained so that each real object is predicted once.

## How It Works

1. A **backbone**, such as a ResNet, turns the image into a feature map.
2. A **transformer encoder** lets every region of the image exchange information with every other region.
3. A **transformer decoder** receives a fixed number of learned vectors called **object queries**, 100 in the original model. Each query gathers evidence from the image.
4. Each query outputs one box and one class, or the special class "no object".

Because the queries also attend to each other, they can avoid reporting the same object twice.

## One-to-One Matching

During training, the model needs to know which prediction is responsible for which real object. DETR solves this with **bipartite matching**: it finds the pairing with the lowest total cost, using the Hungarian algorithm.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

# Rows are predictions, columns are real objects, values are matching costs
cost = np.array([
    [0.9, 0.2],
    [0.1, 0.8],
    [0.6, 0.7],
])
rows, cols = linear_sum_assignment(cost)
print([(int(r), int(c)) for r, c in zip(rows, cols)])
# [(0, 1), (1, 0)]
```

Prediction 2 is left over, so it is trained to say "no object". The real cost combines the class probability, the distance between boxes, and their overlap. Since duplicates are punished in training, DETR does not need non-maximum suppression afterwards.

## Strengths and Weaknesses

**Strengths**

- A simpler pipeline with no anchor boxes and no duplicate removal step.
- Global attention helps with large objects and with relations between objects.
- The same design extends to segmentation.

**Weaknesses of the original model**

- Slow training: it needed several hundred epochs on COCO.
- Weaker results on small objects, since it used a single low-resolution feature map.

## Later Versions

- **Deformable DETR** attends to a few sampled points instead of the whole image. This speeds up training and makes multi-scale features affordable, which helps with small objects.
- **DN-DETR and DINO** add noisy copies of the real boxes during training, which makes matching more stable.
- **RT-DETR** redesigns the encoder for real-time use.

The detector called DINO is unrelated to the self-supervised learning method with the same name.

## When to Use It

A DETR-style model is a good choice when you want to avoid tuning duplicate removal, or when scenes are crowded and overlapping objects are wrongly removed. If you need a small model with mature deployment tools, a detector from the [YOLO family](yolo-family-of-detectors) may be simpler. Test both on your own images.

## Related Topics

See [object detection architectures](object-detection-architectures) for the wider picture and [object detection metrics](object-detection-metrics-iou-nms-map) for comparing detectors.
