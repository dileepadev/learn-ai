---
title: Introduction to OpenCV - The Classic Computer Vision Toolkit
description: Learn how OpenCV handles image I/O, preprocessing, classical vision algorithms, and video capture, and how it complements deep learning pipelines.
---

OpenCV (Open Source Computer Vision Library) is a long-standing C++ library with Python bindings for image and video processing. Even in an era of deep learning, nearly every vision pipeline uses it for reading frames, resizing, color conversion, drawing results, and many classical algorithms.

## Basic Image Operations

```python
import cv2

img = cv2.imread("photo.jpg")                 # NumPy array, shape (H, W, 3)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
small = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 100, 200)
cv2.imwrite("edges.png", edges)
```

Images are plain NumPy arrays, so they pass directly into other libraries.

## The BGR Gotcha

OpenCV loads color images in **BGR** channel order, while most other libraries (Matplotlib, PIL, and nearly all pretrained deep learning models) expect **RGB**. Forgetting `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` before feeding a model is one of the most common sources of mysteriously degraded accuracy.

## Classical Vision Capabilities

- **Filtering and morphology**: blurring, thresholding, erosion and dilation for cleaning up masks.
- **Geometry**: affine and perspective transforms, camera calibration, and undistortion.
- **Features and matching**: ORB and SIFT keypoints for image alignment and stitching.
- **Contours**: `cv2.findContours` for shape analysis and simple object measurement.

## Video and Real-Time Use

```python
cap = cv2.VideoCapture(0)       # webcam index, or a file path / stream URL
while True:
    ok, frame = cap.read()
    if not ok:
        break
    # run detection, draw boxes with cv2.rectangle, etc.
    cv2.imshow("preview", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
```

## Working With Deep Learning

OpenCV's `dnn` module can run models exported to ONNX for inference without a separate deep learning framework, which is convenient for lightweight deployment. More commonly, OpenCV handles the surrounding work, such as decoding frames, preprocessing, and drawing detections, while a framework like PyTorch does the inference. Use classical methods when the problem is well constrained (fixed camera, controlled lighting), since they are fast, need no training data, and are easy to debug.
