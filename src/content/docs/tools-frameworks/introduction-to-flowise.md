---
title: Introduction to Flowise - Drag-and-Drop LLM Application Builder
description: Learn how Flowise lets you assemble chatbots, RAG pipelines, and agents visually from LangChain and LlamaIndex components and expose them through an API.
---

Flowise is an open-source, low-code tool for building LLM applications on a visual canvas. Instead of writing orchestration code, you drag nodes (models, prompts, retrievers, vector stores, tools) onto a canvas and connect them into a flow. Under the hood, the nodes wrap components from frameworks like LangChain and LlamaIndex.

## Getting Started

Flowise runs as a Node.js application that you can self-host.

```bash
npx flowise start
# then open http://localhost:3000
```

It is also available as a Docker image, which is the more typical choice for a persistent deployment.

## What You Can Build

- **Chatflows**: single-agent chat applications, such as a RAG chatbot that loads documents, splits and embeds them, stores them in a vector database, and answers questions with a retrieval chain.
- **Agentflows**: multi-step and multi-agent workflows with tool calling, branching, and human-in-the-loop steps.
- **Tool integrations**: connect external APIs, custom JavaScript functions, and MCP servers so agents can take actions.

## Using a Flow From Your Application

Each saved flow gets an HTTP prediction endpoint, and an embeddable chat widget is available for websites.

```bash
curl http://localhost:3000/api/v1/prediction/<flow-id> \
  -H "Content-Type: application/json" \
  -d '{"question": "What is our refund policy?"}'
```

API keys can be required on these endpoints, and credentials for model providers are stored in Flowise's credential manager rather than inside the flow definition.

## Strengths and Trade-offs

Flowise shortens the path from idea to a working prototype, makes pipelines easy to demonstrate to non-engineers, and lets you swap models or vector stores by replacing a node. The trade-offs are the usual ones for visual builders: complex logic and testing are harder to express than in code, version control of flows is less natural than for source files, and debugging relies on the tool's own tracing. If you secure a deployment, put authentication in front of the admin UI, since it can execute tool nodes. Teams often prototype in Flowise and move stable, critical flows to code with frameworks like [LangChain](introduction-to-langchain) or [LlamaIndex](introduction-to-llamaindex).
