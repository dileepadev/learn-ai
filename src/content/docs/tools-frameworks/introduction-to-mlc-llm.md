---
title: Introduction to MLC LLM - Compiling Language Models for Any Device
description: Learn how MLC LLM uses machine learning compilation to run quantized language models natively on GPUs, phones, laptops, and web browsers.
---

MLC LLM (Machine Learning Compilation for LLMs) is a project for deploying language models across a wide range of hardware from a single compilation-based stack. It is built on Apache TVM, a deep learning compiler, and aims to run the same model on NVIDIA, AMD, Apple, and Intel GPUs, on mobile devices, and inside web browsers.

## The Core Idea

Most inference engines hand-write optimized kernels for specific hardware. MLC instead **compiles** the model: the model is expressed in an intermediate representation, optimized (operator fusion, memory planning, quantization), and lowered to code for the target backend such as CUDA, ROCm, Metal, Vulkan, OpenCL, or WebGPU. This compiler-centric approach is what lets one project cover so many platforms.

## Using It

MLC provides a chat CLI and an OpenAI-compatible server. Models are distributed in pre-converted, quantized MLC format, with many available from the `mlc-ai` organization on Hugging Face.

```bash
# interactive chat with a pre-converted model (substitute a real model ID)
mlc_llm chat HF://mlc-ai/<model-id>

# serve an OpenAI-compatible HTTP API
mlc_llm serve HF://mlc-ai/<model-id>
```

Because the server speaks the OpenAI chat completions format, existing client code can point at it by changing the base URL.

## Deployment Targets

- **Desktop and server GPUs** through CUDA, ROCm, Metal, or Vulkan.
- **iOS and Android** apps that run models fully on-device, with no network connection.
- **Web browsers** through the WebLLM project, which uses WebGPU to run models client-side.

On-device execution keeps user data local and removes per-request API costs, though model size is bounded by device memory, so small, aggressively quantized models are typical on phones.

## Trade-offs

Compiling and converting your own model adds a build step that engines like [llama.cpp](introduction-to-llamacpp) or [Ollama](introduction-to-ollama) avoid. The payoff is reach and tuned performance across many backends. Quantization lowers memory use and increases speed at some quality cost, so evaluate the quantized model on your own tasks. For high-throughput GPU serving in a datacenter, [vLLM](introduction-to-vllm) and [SGLang](introduction-to-sglang) are usually the more common choices, while MLC LLM stands out when portability, mobile, or in-browser execution is the requirement.
