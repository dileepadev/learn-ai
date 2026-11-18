---
title: Introduction to OpenVINO - Optimizing Inference on Intel Hardware
description: Learn how the OpenVINO toolkit converts, quantizes, and runs models efficiently on Intel CPUs, integrated GPUs, and NPUs.
---

OpenVINO is an open-source toolkit from Intel for optimizing and deploying deep learning inference. Its goal is to make models run fast on commodity Intel hardware: CPUs, integrated and discrete GPUs, and NPUs (neural processing units) found in recent laptops, without requiring a datacenter GPU.

## The Workflow

1. **Convert** a model from PyTorch, ONNX, TensorFlow, or another format into OpenVINO's intermediate representation.
2. **Optimize**, for example by compressing weights or quantizing.
3. **Compile** the model for a target device and run inference.

```python
import openvino as ov

core = ov.Core()
print(core.available_devices)                 # e.g. ['CPU', 'GPU', 'NPU']

model = ov.convert_model("model.onnx")        # or ov.convert_model(pytorch_module, example_input=...)
ov.save_model(model, "model.xml")             # writes .xml graph + .bin weights

compiled = core.compile_model("model.xml", device_name="CPU")
result = compiled(input_array)[compiled.output(0)]
```

Passing `device_name="AUTO"` lets the runtime choose a device, and performance hints such as `LATENCY` or `THROUGHPUT` tune how requests are scheduled.

## Quantization With NNCF

The Neural Network Compression Framework (NNCF) provides post-training quantization and weight compression, typically reducing models to 8-bit or lower precision. Because quantization can change accuracy, always re-evaluate on a representative validation set after compressing, and compare against the original model.

## LLMs and Generative Models

For language and generative models, OpenVINO integrates with Hugging Face through `optimum-intel`, and the OpenVINO GenAI package offers a higher-level API for running LLMs and image or speech models with weight-compressed formats on CPU and NPU. This makes local, private inference possible on machines with no discrete GPU.

## When It Makes Sense

OpenVINO is a good fit when your deployment target is Intel hardware: edge devices, industrial PCs, laptops, or CPU-only servers where cost matters. If you are already running on NVIDIA GPUs, tools like [TensorRT-LLM](introduction-to-tensorrt-llm) or [vLLM](introduction-to-vllm) are the more natural choice. Measure on your actual target device, since speedups depend heavily on the model, precision, and CPU generation.
