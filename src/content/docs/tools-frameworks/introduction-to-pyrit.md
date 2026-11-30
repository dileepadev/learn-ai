---
title: Introduction to PyRIT - Red-Teaming Generative AI Systems
description: Learn how Microsoft's PyRIT framework structures automated and multi-turn adversarial testing of generative AI systems using targets, converters, scorers, and memory.
---

PyRIT (Python Risk Identification Tool for generative AI) is an open-source framework from Microsoft's AI Red Team for probing generative AI systems for risks. It was built from the team's experience red-teaming real products, and it helps automate the repetitive parts of that work so human testers can concentrate on creative attacks and analysis.

> **Important:**
> Use PyRIT only against systems you own or are explicitly authorized to test, and follow the terms of any service you connect it to.

## Why a Framework

Manual red-teaming does not scale: a single model might need thousands of prompt variations across many harm categories, and multi-turn attacks need a conversation that adapts to each reply. PyRIT provides reusable building blocks so those campaigns can be scripted, repeated, and compared.

## Building Blocks

- **Targets**: the system under test, such as a model endpoint, a chat application, or a custom API wrapper.
- **Datasets**: seed prompts organized by risk category, which attacks start from.
- **Converters**: transformations that rewrite a prompt, such as translating it, encoding it, or paraphrasing it, to test whether defenses depend on surface wording.
- **Attacks (orchestrators)**: strategies that drive the interaction, from sending a batch of single prompts to running multi-turn conversations where an attacker model adapts based on the target's responses.
- **Scorers**: classifiers, often LLM-based, that judge whether a response is harmful, whether a refusal occurred, or whether a goal was achieved.
- **Memory**: a database that stores prompts, responses, and scores so results can be reviewed, replayed, and compared across runs.

The project's class names and entry points have been evolving, with terminology such as orchestrators being reorganized, so follow the current documentation for exact code.

## What It Measures

Red-team results describe **where a system failed against the attacks tried**, not a proof of safety. Because scoring is itself automated, sample the flagged and unflagged results by hand to estimate scorer accuracy. Test the whole application, including system prompts, retrieval content, and tools, not only the base model, since risk often comes from the integration.

## Where It Fits

PyRIT suits teams doing structured pre-release testing and regression checks after model or prompt changes. It is complementary to [garak](introduction-to-garak), which runs broad probe suites as a scanner, and [promptfoo](introduction-to-promptfoo), which integrates red-team cases into evaluation configs. Findings should feed mitigations such as the controls in [LLM agent guardrails](llm-agent-guardrails). For concepts behind the attacks, see [adversarial machine learning](../ai-ethics-governance/adversarial-machine-learning).
