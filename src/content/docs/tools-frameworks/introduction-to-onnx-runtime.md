---
title: Introduction to ONNX Runtime - Cross-Platform High-Performance Inference
description: Learn how ONNX Runtime executes ONNX models efficiently across CPUs, GPUs, and accelerators using graph optimizations, execution providers, and quantization.
---

ONNX Runtime (ORT) is a high-performance inference engine for models in the [ONNX](introduction-to-onnx) format. ONNX is an open interchange format, so a model trained in PyTorch, TensorFlow, or scikit-learn can be exported once, and ONNX Runtime runs it on many different platforms with a single API, without requiring the training framework at deployment time.

## Basic Inference

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(
    "model.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name
x = np.random.rand(1, 3, 224, 224).astype(np.float32)
outputs = session.run(None, {input_name: x})
```

The `providers` list is ordered by preference: ORT assigns operations to the first provider that supports them and falls back to the next, ending with the CPU.

## Execution Providers

Execution providers connect ORT to hardware-specific libraries. Common ones include CPU, CUDA and TensorRT for NVIDIA GPUs, DirectML for Windows GPUs, CoreML on Apple devices, OpenVINO for Intel hardware, and others for mobile and edge accelerators. Which are available depends on the package you install, so you generally install a specific build such as the GPU variant.

## Why It Is Often Faster

- **Graph optimizations**: constant folding, operator fusion, and redundant-node elimination are applied when the session loads, with tunable optimization levels.
- **Quantization**: reducing weights and activations to 8-bit integers reduces memory and speeds up CPU inference.
- **Efficient runtime**: no Python training framework overhead, and support for threading controls and memory planning.

```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic("model.onnx", "model.int8.onnx", weight_type=QuantType.QInt8)
```

Quantization can reduce accuracy, so compare outputs and task metrics against the original model on a validation set.

## Where It Runs

ORT supports servers, desktop applications, mobile (Android and iOS), and browsers (through WebAssembly and WebGPU backends), and has bindings for Python, C++, C#, Java, and JavaScript. It is also used for transformer inference and has tooling for generative models.

## Practical Notes

Export problems usually come from unsupported operators, dynamic shapes, or control flow, so verify that the exported model's outputs match the original numerically. Pin the opset version and test on the target hardware, since performance varies by provider. For Intel-focused optimization see [OpenVINO](introduction-to-openvino), for NVIDIA-specific serving see [Triton Inference Server](introduction-to-triton-inference-server), and for compression techniques see [model compression](model-compression).
