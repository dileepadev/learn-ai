---
title: Introduction to LLM Guard - Input and Output Scanners for LLM Applications
description: Learn how LLM Guard sanitizes prompts and responses with modular scanners for PII, prompt injection, toxicity, secrets, and other risks.
---

LLM Guard is an open-source toolkit from Protect AI that wraps language model calls with security scanners. Instead of trusting what users send to the model and what the model sends back, you run each through a configurable set of checks that can flag, modify, or block content.

## Two Directions of Scanning

- **Input scanners** inspect prompts before they reach the model. Examples include detecting prompt injection, anonymizing personal data, finding secrets such as API keys, rejecting banned topics or substrings, and flagging toxic language.
- **Output scanners** inspect responses before they reach the user. Examples include re-inserting anonymized values, detecting sensitive data, checking relevance to the prompt, flagging refusals, and catching malicious URLs or code.

## Basic Usage

```python
from llm_guard import scan_prompt
from llm_guard.input_scanners import Anonymize, PromptInjection, Toxicity
from llm_guard.vault import Vault

vault = Vault()        # stores original values so they can be restored in the output
input_scanners = [Anonymize(vault), Toxicity(), PromptInjection()]

sanitized_prompt, results_valid, results_score = scan_prompt(input_scanners, user_prompt)

if not all(results_valid.values()):
    raise ValueError(f"Prompt rejected: {results_score}")
```

Each scanner returns a sanitized version of the text, a pass or fail flag, and a risk score. Output scanning uses the matching `scan_output` function with a list of output scanners and receives both the prompt and the model response.

## Why Anonymize and Deanonymize

The `Anonymize` input scanner replaces personal data (names, emails, phone numbers) with placeholders before the text goes to a third-party model, and the vault allows the `Deanonymize` output scanner to restore the real values in the final answer. This reduces what leaves your boundary, a useful privacy measure that complements specialized tools such as [Presidio](introduction-to-presidio).

## Limits to Keep in Mind

- **Scanners are probabilistic.** Many rely on classifier models, so they produce false positives and false negatives. Prompt injection detection in particular is an evolving arms race and cannot be treated as a guarantee.
- **Latency and cost.** Each scanner adds model inference time, so choose only those you need and consider running them in parallel or on the fly with thresholds tuned to your risk tolerance.
- **Defense in depth.** Scanning is one layer. Restrict agent permissions, validate tool arguments, and apply least privilege, as described in [LLM agent guardrails](llm-agent-guardrails).

Compare with [Guardrails AI](introduction-to-guardrails-ai) and [NeMo Guardrails](introduction-to-nemo-guardrails), which emphasize output validation and dialogue policies. Check the project's current maintenance status and license before adopting it.
