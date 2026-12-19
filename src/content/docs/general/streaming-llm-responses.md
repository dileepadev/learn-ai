---
title: Streaming LLM Responses - Showing Text as It Is Generated
description: Learn how token streaming makes AI apps feel faster, how server-sent events deliver it, and how to handle errors, cancellation, and structured output.
---

A language model produces its answer one token at a time. An app can wait for the whole answer, or it can **stream** each piece to the user as it arrives. Streaming doesn't make the model finish sooner, but it changes how fast the app feels.

## Two Kinds of Latency

- **Time to first token**: how long until something appears.
- **Total time**: how long until the answer is complete.

If an answer takes 12 seconds in total and the first words appear after half a second, the user is reading almost immediately. Without streaming, the same user stares at a blank screen for 12 seconds. Track both numbers, because they have different causes: a long prompt mostly affects the first, and a long answer mostly affects the second.

## How It Travels

Most model APIs stream over HTTP with **server-sent events** (SSE), a simple text format in which each message starts with `data:` and ends with a blank line. WebSockets also work, and are useful when the client has to send data during the answer, as in voice apps.

```python
import asyncio
import json

async def fake_model(prompt):
    for piece in ["Streaming ", "feels ", "faster."]:
        await asyncio.sleep(0.1)
        yield piece

async def sse_events(prompt):
    try:
        async for piece in fake_model(prompt):
            yield f"data: {json.dumps({'text': piece})}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"
    except Exception:
        yield f"data: {json.dumps({'error': 'The answer was interrupted.'})}\n\n"

async def main():
    async for event in sse_events("hello"):
        print(event, end="")

asyncio.run(main())
```

In a web framework, return this generator as a streaming response with the content type `text/event-stream`. The explicit `done` message lets the client tell a finished answer from a dropped connection.

## Problems to Plan For

- **Errors after the start.** The status code 200 has already been sent, so a later failure must be reported inside the stream.
- **Cancellation.** When the user presses stop or closes the page, stop the request to the model as well, or you keep paying for text nobody reads.
- **Buffering.** Proxies and compression can hold the text back and release it all at once. If streaming works locally but not in production, check this first.
- **Partial formatting.** Markdown arrives in fragments, such as an unclosed code block. Use a renderer that copes with that, and clean model output before showing it as HTML.
- **Accessibility.** Screen readers may announce every fragment. Announce complete sentences or the finished answer.

## Structured Output and Tools

Half a JSON object can't be parsed. Either wait for the complete object or use a parser that accepts partial JSON, and act only on the complete version. The same applies to tool calls: never run a tool until all of its arguments have arrived.

Streaming also makes safety checks harder, because text is shown before the full answer can be checked. For sensitive uses, check in small sections with a short delay, or don't stream.

## When Not to Stream

Skip streaming for background jobs, for very short answers, and when another program rather than a person reads the result. A complete response is simpler to retry, cache, and validate.

## Related Topics

See [latency optimization](latency-optimization-for-ai-apps) for making responses faster, [structured outputs](structured-outputs) for reliable JSON, and [rate limits and retries](rate-limits-and-retries-for-llm-apis) for handling failed requests.
