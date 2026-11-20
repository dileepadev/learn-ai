---
title: Introduction to ComfyUI - Node-Based Workflows for Diffusion Models
description: Learn how ComfyUI exposes the stages of image and video generation as a graph of nodes, enabling reproducible, shareable, and automatable generative pipelines.
---

ComfyUI is an open-source, node-based interface for diffusion models. Rather than presenting a fixed form with a prompt box and a few sliders, it shows every stage of generation (loading a checkpoint, encoding text, sampling, decoding to pixels) as a node that you connect with wires. This gives precise control over the pipeline and makes complex workflows possible.

## What a Basic Graph Looks Like

A minimal text-to-image workflow chains these nodes:

1. **Load Checkpoint**: loads the model, producing the diffusion model, text encoder (CLIP), and VAE.
2. **CLIP Text Encode** (two of them): turn the positive and negative prompts into conditioning.
3. **Empty Latent Image**: sets the resolution and batch size of the starting noise.
4. **KSampler**: runs the denoising loop with the chosen sampler, scheduler, step count, CFG scale, and seed.
5. **VAE Decode** and **Save Image**: convert the latent to an image and write it to disk.

Adding LoRAs, ControlNet conditioning, image-to-image, inpainting, upscaling, or video models means inserting more nodes into the graph.

## Why the Graph Approach Helps

- **Reproducibility**: generated images embed the workflow in their metadata, so dragging an image back into ComfyUI restores the full graph and seed.
- **Efficiency**: it caches node outputs and re-executes only the parts of the graph that changed, so tweaking a late-stage setting does not repeat earlier work.
- **Extensibility**: a large ecosystem of community custom nodes adds new models, preprocessors, and utilities, and a node manager helps install them.

## Automation

ComfyUI runs a local server (port 8188 by default) with an HTTP and WebSocket API. You export a workflow in API format and submit it as JSON, which lets scripts and applications run generation in batches or as a backend service.

## Practical Considerations

- **VRAM is the main limit.** ComfyUI offloads models to system memory when needed, and supports lower-precision and quantized model variants, so it can run on modest GPUs, with slower generation.
- **Vet custom nodes.** They are arbitrary Python code that runs on your machine, so install only from sources you trust.
- **Respect model licenses.** Checkpoints and LoRAs carry their own terms, which can restrict commercial use.

For code-first generation, see [Hugging Face Diffusers](introduction-to-diffusers), which exposes the same building blocks as a Python library.
