---
title: Object Detection Metrics - IoU, Non-Maximum Suppression, and mAP
description: Learn how intersection over union, non-maximum suppression, and mean average precision work together, and how to read detection benchmark scores.
---

An object detector outputs boxes, classes, and confidence scores. Judging it is harder than judging a classifier, because a box can be nearly right, and the same object can be found twice. Three ideas cover most of what you need: IoU, NMS, and mAP.

## Intersection over Union

IoU measures how well two boxes agree. It is the area they share divided by the area they cover together: 1 means identical, and 0 means no overlap.

```python
def iou(a, b):
    """Boxes are (x1, y1, x2, y2)."""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    shared = width * height
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    union = area(a) + area(b) - shared
    return shared / union if union else 0.0

print(round(iou((0, 0, 10, 10), (5, 0, 15, 10)), 3))  # 0.333
```

Two boxes that each cover half of the other score only 0.33, so an IoU of 0.5 is stricter than it sounds.

## Non-Maximum Suppression

Many detectors report several boxes around one object. Non-maximum suppression (NMS) keeps the most confident box and removes others that overlap it too much.

```python
def nms(boxes, scores, threshold=0.5):
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order if iou(boxes[best], boxes[i]) < threshold]
    return keep
```

NMS is normally applied to each class separately. If the threshold is too low, it deletes real objects standing close together. If it is too high, duplicates stay.

## Precision, Recall, and Average Precision

A detection counts as correct if its class is right and its IoU with a real object passes a threshold. Each real object can be matched only once, so extra boxes count as false positives.

- **Precision**: what share of the detections are correct.
- **Recall**: what share of the real objects were found.

Lowering the confidence cut-off raises recall and usually lowers precision. **Average precision** (AP) summarizes that whole curve for one class. **Mean average precision** (mAP) is the average over all classes.

## Reading the Numbers

- **mAP@0.5** counts a detection as correct at an IoU of 0.5. It is forgiving about box position.
- **mAP@0.5:0.95**, the main COCO metric, averages over ten thresholds from 0.5 to 0.95. It rewards precise boxes and is never higher than mAP@0.5 for the same model.
- **AP by size** reports small, medium, and large objects separately.

Never compare an mAP@0.5 from one source with an mAP@0.5:0.95 from another.

## Practical Advice

- Look at AP for each class. A good average can hide a class that fails completely.
- mAP does not choose a confidence threshold for you. Pick one from the precision and recall your application needs.
- Check the labels when results look odd. Missing or loose boxes in the test set limit the score of any model.

## Related Topics

See [object detection architectures](object-detection-architectures) for the models being measured, and [detection transformers](detection-transformers-detr) for detectors that do not need NMS.
