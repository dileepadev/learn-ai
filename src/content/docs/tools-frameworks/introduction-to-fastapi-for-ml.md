---
title: Introduction to FastAPI for Serving Machine Learning Models
description: Learn how to wrap a trained model in a typed, documented HTTP API with FastAPI, including model loading, request validation, and common serving pitfalls.
---

FastAPI is a Python web framework built on type hints and Pydantic. It is a popular way to put a model behind an HTTP endpoint because it validates inputs automatically, generates interactive OpenAPI documentation, and is simple enough to stay out of the way.

## A Minimal Prediction Service

```python
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    models["clf"] = joblib.load("model.joblib")   # load once at startup
    yield
    models.clear()

app = FastAPI(lifespan=lifespan)

class Features(BaseModel):
    values: list[float]

class Prediction(BaseModel):
    label: int

@app.post("/predict", response_model=Prediction)
def predict(features: Features):
    label = models["clf"].predict([features.values])[0]
    return Prediction(label=int(label))
```

Run it with `uvicorn main:app --host 0.0.0.0 --port 8000`, and visit `/docs` for the generated Swagger UI.

## Practices That Matter

- **Load the model once.** Loading inside the request handler repeats expensive work on every call. Use the lifespan hook, as above.
- **Validate at the boundary.** Pydantic models reject malformed input with a clear 422 response before it reaches your model. Add constraints such as `Field(min_length=..., max_length=...)` to bound input size.
- **Understand `def` versus `async def`.** A plain `def` endpoint runs in a thread pool, which is appropriate for blocking, CPU-bound inference. An `async def` endpoint runs on the event loop, so calling blocking model code inside it stalls every other request.
- **Add health endpoints.** A `/health` route (and optionally `/ready`, which checks the model is loaded) lets orchestrators like Kubernetes route traffic correctly.
- **Version your API.** Use prefixes like `/v1/predict` so you can change the schema without breaking clients.

## Limits of a Plain FastAPI Service

FastAPI handles requests, but it does not by itself provide dynamic batching, GPU scheduling, or model versioning. A single Python worker running a large model can become a bottleneck, and running multiple workers duplicates model memory. For high-throughput GPU inference, dedicated servers such as [Triton Inference Server](introduction-to-triton-inference-server), [BentoML](introduction-to-bentoml), or [vLLM](introduction-to-vllm) are better suited, though FastAPI remains an excellent choice for lightweight models, prototypes, and the glue layer around them.
