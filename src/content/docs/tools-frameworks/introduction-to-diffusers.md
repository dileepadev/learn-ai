---
title: Introduction to Hugging Face Diffusers - Image and Video Generation in Python
description: Learn how the Diffusers library packages pipelines, schedulers, and models for text-to-image generation, LoRA adapters, and memory-efficient inference.
---

Diffusers is Hugging Face's library for diffusion models. It provides ready-to-use pipelines for generating images, video, and audio, and exposes the underlying components so you can customize them or train your own.

## Three Building Blocks

- **Pipelines**: end-to-end objects that bundle everything needed to generate output from a prompt.
- **Models**: the neural networks inside a pipeline, such as the UNet or transformer denoiser and the VAE.
- **Schedulers**: algorithms that control the noising and denoising steps. Swapping one changes the speed and quality trade-off without retraining the model.

## Generating an Image

```python
import torch
from diffusers import AutoPipelineForText2Image

pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
).to("cuda")

image = pipe(
    prompt="a watercolor painting of a lighthouse at dawn",
    num_inference_steps=30,
    guidance_scale=7.0,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("lighthouse.png")
```

`AutoPipelineForText2Image` picks the right pipeline class for the checkpoint, and fixing the generator seed makes results reproducible.

## Customization

```python
pipe.load_lora_weights("path/or/hub-id-of-lora")   # apply a LoRA style or subject adapter
```

Diffusers supports LoRA adapters, ControlNet for structural guidance (edges, depth, pose), image-to-image, inpainting, and IP-Adapter for image prompts. It also includes training scripts for fine-tuning with DreamBooth and LoRA.

## Fitting Models Into Memory

- Load in `float16` or `bfloat16` instead of `float32` to roughly halve memory use.
- `pipe.enable_model_cpu_offload()` keeps only the active component on the GPU, trading speed for memory.
- Quantization and `torch.compile` can further reduce memory and latency on supported hardware.

## Practical Notes

Model weights come with licenses that may limit commercial use, so check each checkpoint's terms. Generated images can reproduce biases or problematic content from training data, and many checkpoints ship with or recommend a safety checker. For a graphical, node-based way of building the same kinds of pipelines, see [ComfyUI](introduction-to-comfyui).
