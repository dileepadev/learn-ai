---
title: Introduction to garak - An LLM Vulnerability Scanner
description: Learn how garak probes language models for weaknesses such as prompt injection, jailbreaks, data leakage, and toxic output, and how to use it as part of authorized red-teaming.
---

garak (Generative AI Red-teaming and Assessment Kit) is an open-source vulnerability scanner for language models, originally created by NVIDIA researchers. It is often described as "nmap for LLMs": it sends large numbers of adversarial and edge-case prompts to a model and reports where the model fails.

> **Important:**
> Only scan models and endpoints you own or have explicit authorization to test. Running adversarial probes against a third-party service can violate its terms of use.

## How It Is Structured

garak separates the work into pluggable parts:

- **Generators**: connect to the system under test, such as a Hugging Face model, an OpenAI-compatible API, or a custom REST endpoint.
- **Probes**: generate attack prompts for a category of weakness, for example prompt injection, encoding-based bypasses, jailbreak templates, training-data replay, or generation of toxic or misleading content.
- **Detectors**: examine the model's responses and decide whether a probe succeeded, for example by pattern matching or by using a classifier.
- **Evaluators and reports**: aggregate the results into pass and fail rates per probe.

## Running a Scan

```bash
pip install garak

# list the available probes
python -m garak --list_probes

# run the encoding probes against a Hugging Face model
python -m garak --model_type huggingface --model_name gpt2 --probes encoding
```

Each run writes a detailed log and report of every prompt, response, and detector verdict, so you can review specific failures instead of only a summary score.

## Interpreting Results

A failure rate is a signal, not a verdict. Detectors have false positives and false negatives, and a "pass" on a set of probes does not prove a model is safe, because it only covers the attacks that were tried. Review sample failures manually, and judge severity by what the model can do in your application: a jailbreak matters far more for an agent with tool access than for a chatbot that only returns text.

## Where It Fits

garak works well as a repeatable baseline in a model-evaluation or CI pipeline, to catch regressions when you change the model, system prompt, or guardrails. It complements, rather than replaces, application-specific testing and manual red-teaming. Related tools include [promptfoo](introduction-to-promptfoo), which supports red-team test suites, and [Guardrails AI](introduction-to-guardrails-ai) and [NeMo Guardrails](introduction-to-nemo-guardrails) for runtime defenses. For background on the attack types, see [adversarial machine learning](../ai-ethics-governance/adversarial-machine-learning).
