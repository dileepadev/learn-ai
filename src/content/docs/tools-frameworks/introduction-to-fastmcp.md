---
title: Introduction to FastMCP - Building MCP Servers in Python
description: Learn how FastMCP lets you expose Python functions as tools, resources, and prompts for AI clients using the Model Context Protocol with minimal boilerplate.
---

FastMCP is a Python framework for building [Model Context Protocol](introduction-to-mcp) (MCP) servers and clients. MCP is the open standard that lets AI applications discover and call external tools and data sources. FastMCP handles the protocol details (schemas, transports, message handling) so you can write ordinary Python functions and have them exposed to an LLM client. Its first version was incorporated into the official MCP Python SDK, and the standalone `fastmcp` package continues to extend it with additional features.

## A Minimal Server

```python
from fastmcp import FastMCP

mcp = FastMCP("Demo Server")

@mcp.tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@mcp.resource("greeting://{name}")
def greeting(name: str) -> str:
    """Return a personalized greeting."""
    return f"Hello, {name}!"

@mcp.prompt
def review_code(code: str) -> str:
    """Create a prompt asking for a code review."""
    return f"Please review this code and point out bugs:\n\n{code}"

if __name__ == "__main__":
    mcp.run()
```

FastMCP builds each tool's JSON schema from the **type hints** and uses the **docstring** as the description the model sees, so clear annotations and descriptions directly improve how reliably a model uses your tools.

## The Three Primitives

- **Tools**: functions the model can call to take actions or compute results.
- **Resources**: read-only data identified by URI, which a client can load into context.
- **Prompts**: reusable, parameterized prompt templates.

## Transports and Clients

By default `mcp.run()` uses the stdio transport, which is how desktop clients typically launch a local server as a subprocess. For remote or shared servers, an HTTP-based transport lets multiple clients connect over the network. FastMCP also includes a client, which is convenient for testing a server programmatically:

```python
import asyncio
from fastmcp import Client

async def main():
    async with Client("server.py") as client:
        result = await client.call_tool("add", {"a": 2, "b": 3})
        print(result)

asyncio.run(main())
```

## Design and Security Notes

Keep tools narrowly scoped, validate arguments, and return concise results, since everything returned consumes the model's context. Tools run with whatever access your server process has, so apply least privilege, and require authentication on any network-exposed server. Remember that tool inputs originate from a model that may have been influenced by untrusted content, so treat them as untrusted, as discussed in [LLM agent guardrails](llm-agent-guardrails).
