---
title: Rate Limits and Retries for LLM APIs - Building Apps That Survive Busy Periods
description: Learn how LLM API limits work, which errors to retry, how exponential backoff with jitter helps, and how to control load before limits are reached.
---

Hosted model APIs limit how much each customer can use at a time. An app that works in a demo can start failing as soon as real users arrive. Handling limits well is mostly about two things: **retrying the right errors in the right way**, and **sending less in the first place**.

## What Is Limited

Providers usually limit several things at once:

- **Requests per minute**
- **Tokens per minute**, often counted separately for input and output
- **Requests running at the same time**
- **Total use per day or month**

You can stay far below the request limit and still hit the token limit with a few long documents. Going over a limit normally returns the HTTP status **429**, often with a `Retry-After` header that says how long to wait.

## What to Retry

| Error | Retry? |
| --- | --- |
| 429, rate limit | Yes, after waiting |
| 500, 502, 503, 504, or overloaded | Yes, after waiting |
| Connection dropped or timed out | Yes, if repeating the request is safe |
| 400, invalid request | No, fix the request |
| 401 or 403, not allowed | No, fix the key or permissions |

A 429 can also mean that a spending limit or quota has run out. Waiting a few seconds won't help then, so read the error message as well as the code.

## Backoff with Jitter

If every client retries after exactly one second, they all return together and overload the service again. **Exponential backoff** doubles the wait after each failure, and **jitter** makes it random so that retries spread out.

```python
import random
import time

class RetryableError(Exception):
    def __init__(self, retry_after=None):
        super().__init__("temporary failure")
        self.retry_after = retry_after

def with_retries(call, attempts=5, base=1.0, cap=30.0, sleep=time.sleep):
    for attempt in range(attempts):
        try:
            return call()
        except RetryableError as error:
            if attempt == attempts - 1:
                raise
            wait = random.uniform(0, min(cap, base * 2 ** attempt))
            if error.retry_after is not None:
                wait += error.retry_after   # never come back sooner than asked
            sleep(wait)
```

Many official client libraries already retry. Check before adding your own, because three retries in the library inside three in your code can turn one request into many.

## Reducing the Load

- **Limit concurrency** with a queue or semaphore, so that bursts wait in your app and don't fail at the provider.
- **Estimate tokens before sending**, and keep your own running count per minute.
- **Set a sensible maximum output length.** Some providers count the maximum you ask for against the limit.
- **Shorten prompts and cache** repeated context or answers.
- **Move work that isn't urgent** to a batch API, which usually has separate limits and lower prices.
- **Share fairly.** Give each of your own users a limit, so that one heavy user can't block the rest.

## When Retries Are Not Enough

Set an overall time limit, because a user won't wait through five retries. After that, fall back to another model, a cached answer, or a clear message. If failures continue, a **circuit breaker** stops sending requests for a short time and lets the service recover.

Take care with agents: retrying a step that already sent an email or placed an order repeats the action. Give such actions a unique key so that they run only once.

Track how often you retry, not only how often you fail. A rising retry rate is the early warning that you are close to a limit.

## Related Topics

See [AI fallback strategies](ai-fallback-strategies) for what to do when a model is unavailable, [LLM caching strategies](llm-caching-strategies) for avoiding repeated calls, and [streaming LLM responses](streaming-llm-responses) for handling errors in the middle of an answer.
