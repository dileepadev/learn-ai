---
title: Introduction to Inspect - A Framework for Evaluating Language Models and Agents
description: Learn how the Inspect framework structures LLM evaluations as tasks made of datasets, solvers, and scorers, with support for tools, agents, and sandboxed execution.
---

Inspect (the `inspect-ai` package) is an open-source framework for evaluating large language models, created by the UK AI Security Institute. It provides a structured way to write evaluations that are reproducible, shareable, and able to cover everything from simple question answering to multi-step agent tasks.

## The Three Parts of a Task

An evaluation is defined as a **task** with:

- **Dataset**: the samples to run, each with an input and, usually, a target answer.
- **Solver**: the steps that produce an answer from the input, such as a plain model call, a chain-of-thought prompt, or a tool-using agent loop.
- **Scorer**: the logic that grades the output, which may be an exact or fuzzy match, a pattern check, or a model acting as a grader.

```python
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
from inspect_ai.solver import generate

@task
def capitals():
    return Task(
        dataset=[
            Sample(input="What is the capital of France? Answer with one word.", target="Paris"),
            Sample(input="What is the capital of Japan? Answer with one word.", target="Tokyo"),
        ],
        solver=[generate()],
        scorer=match(),
    )
```

Run it against any supported model provider:

```bash
inspect eval capitals.py --model openai/gpt-4o
inspect view          # browse logs in a local web viewer
```

## Capabilities

- **Provider independence**: the same task runs against many hosted and local model providers by changing the model string.
- **Logs and viewer**: each run records every sample, message, tool call, and score, so you can read individual transcripts instead of relying only on an aggregate number.
- **Tools and agents**: solvers can give the model tools, and built-in agent components support multi-step tasks.
- **Sandboxing**: tasks that run code or shell commands can execute in isolated environments such as Docker containers, which is essential when evaluating agents that act on a system.
- **Model-graded scoring** for open-ended answers.
- **Parallelism and resumability** for running large evaluations.

## Good Evaluation Practice

An evaluation is only as meaningful as its design. Check that the scorer actually measures what you intend, read samples of failures to catch grading bugs, run multiple epochs to account for sampling randomness, and keep test data out of any training or prompt-tuning. Model-graded scores should be validated against human judgments, as discussed in [LLM as a judge](llm-as-a-judge).

## Where It Fits

Inspect is well suited to capability and safety evaluations and to research settings that need transcripts and reproducibility. For application-level testing with metrics and CI integration see [DeepEval](introduction-to-deepeval) and [promptfoo](introduction-to-promptfoo), and for RAG-specific metrics see [RAGAS](introduction-to-ragas).
