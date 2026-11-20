---
title: Introduction to Langflow - Visual Builder for Agents and RAG in Python
description: Learn how Langflow combines a drag-and-drop canvas with Python-extensible components to build, test, and serve LLM workflows.
---

Langflow is an open-source, Python-based visual environment for building AI agents and retrieval-augmented generation (RAG) workflows. You compose flows from components on a canvas, test them interactively in a built-in playground, and then serve them as APIs.

## Installation and Launch

```bash
pip install langflow
langflow run
# the UI is served at http://127.0.0.1:7860
```

Because it is a Python application, Langflow fits naturally into environments where the rest of the ML stack is already Python.

## Core Concepts

- **Components**: nodes for language models, prompts, embeddings, vector stores, document loaders, tools, and agents. Each exposes inputs and outputs that you wire together.
- **Flows**: a connected graph of components that represents one application, saved as JSON so it can be exported, shared, and versioned.
- **Playground**: a chat panel for running a flow and inspecting what each component received and produced, which helps with debugging prompts and retrieval.
- **Custom components**: you can write your own components in Python, which keeps the visual tool from becoming a ceiling on what you can build.

## Running Flows Programmatically

Every flow can be called over HTTP, so a flow built visually becomes a backend service for an application. Flows can also be exposed as tools through the Model Context Protocol (MCP), letting other agents and clients invoke them, and Langflow can act as an MCP client to use external tools.

## Observability and Deployment

Langflow can send traces to observability platforms such as [Langfuse](introduction-to-langfuse) or [LangSmith](introduction-to-langsmith), which is important once a flow is serving real users. For deployment, run it behind authentication, store secrets as environment-backed variables rather than in the flow JSON, and pin the Langflow version, since component interfaces can change between releases.

## When to Choose It

Langflow suits rapid prototyping, workshops, and teams where domain experts need to inspect or tweak a workflow without reading code. As with other visual builders, flows with heavy branching logic or strict testing needs often graduate to a code-first framework such as [LangGraph](building-agents-with-langgraph). Comparing it against [Flowise](introduction-to-flowise) and [Dify](introduction-to-dify) is worthwhile, since they target a similar audience with different ecosystems.
