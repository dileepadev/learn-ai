---
title: Introduction to Llama Stack - A Standard API for Building Generative AI Applications
description: Learn how Llama Stack defines a unified set of APIs for inference, agents, safety, retrieval, and evaluation, with pluggable providers for different deployment environments.
---

Llama Stack is an open-source project from Meta that defines a standard set of APIs for building generative AI applications, together with implementations ("distributions") that bundle the supporting pieces. The goal is to make the building blocks beyond raw model inference consistent, so an application written against the stack can move between local development, on-premises servers, and cloud services without being rewritten.

## The Problem It Targets

A real application needs more than a model: it needs inference, retrieval over documents, tool calling, safety filtering, agent orchestration, telemetry, and evaluation. Each of these is typically provided by a different vendor or library with its own interface. Llama Stack specifies an API surface for them so that implementations can be substituted.

## API Areas

The stack groups functionality into APIs such as:

- **Inference**: chat and text completion, and embeddings.
- **Agents**: multi-turn agentic workflows with tool use and memory.
- **Vector I/O and RAG**: storing and querying embeddings for retrieval.
- **Safety**: running shields over inputs and outputs.
- **Tool runtime**: executing tools, including search and Model Context Protocol (MCP) servers.
- **Evaluation and datasets**: scoring models and applications.
- **Telemetry**: tracing and metrics.

## Providers and Distributions

Each API can be backed by different **providers**. For example, inference might be served by a local engine such as [Ollama](introduction-to-ollama) or [vLLM](introduction-to-vllm), or by a hosted service, while the vector store might be a local database in development and a managed one in production. A **distribution** is a prepackaged combination of providers for a target environment, started as a server that exposes the unified API.

## Using It

Applications talk to the stack server through client SDKs (Python and others) or over HTTP, and the server also offers OpenAI-compatible endpoints for some APIs, which helps migrate existing code. Because the project evolves quickly, the exact CLI commands, client class names, and the set of supported APIs change between releases, so follow the current documentation rather than older examples.

## Trade-offs

The benefit is portability and a coherent set of primitives. The costs are an extra server layer to operate, a younger and fast-moving API surface, and the fact that a lowest-common-denominator abstraction may not expose provider-specific features you want. Teams already committed to one framework, such as [LangChain](introduction-to-langchain) or [LlamaIndex](introduction-to-llamaindex), should weigh whether another abstraction layer is needed. It can be a good fit when you want to run the same application against local models during development and different infrastructure in production, and it relates closely to the tool-connection standard described in [MCP](introduction-to-mcp).
