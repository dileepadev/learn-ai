---
title: Introduction to Text Embeddings Inference - A High-Throughput Embedding Server
description: Learn how Hugging Face's Text Embeddings Inference (TEI) serves embedding, reranking, and sequence classification models with token-based batching and a simple HTTP API.
---

Text Embeddings Inference (TEI) is a purpose-built inference server from Hugging Face for text embedding models, rerankers, and sequence classifiers. Retrieval systems embed huge numbers of documents and queries, so embedding throughput and latency matter. Running those models through a generic server leaves performance on the table, and TEI specializes in this one workload.

## Why a Dedicated Server

Embedding models are typically encoder-only transformers, not autoregressive decoders, so engines designed for text generation (with KV caches and token streaming) are not the right fit. TEI is written in Rust and includes:

- **Token-based dynamic batching**: requests are combined by total token count, which keeps the hardware busy even when requests vary in length.
- **Optimized kernels**: Flash Attention and other optimizations on supported GPUs, plus CPU builds.
- **Fast startup**: no model graph compilation step, and safetensors weights load quickly.
- **Production features**: Prometheus metrics, OpenTelemetry tracing, and request limits.

## Running It

```bash
docker run -p 8080:80 -v $PWD/data:/data --pull always \
  ghcr.io/huggingface/text-embeddings-inference:cpu-latest \
  --model-id BAAI/bge-small-en-v1.5
```

GPU images are published for specific GPU architectures, so choose the image tag that matches your hardware, and check the project's current docs for the exact tag.

## Calling the API

```bash
curl 127.0.0.1:8080/embed \
  -X POST \
  -H 'Content-Type: application/json' \
  -d '{"inputs": ["What is deep learning?", "How do transformers work?"]}'
```

The `/embed` route returns one vector per input. TEI also offers an OpenAI-compatible `/v1/embeddings` route, so existing client libraries can use it by changing the base URL, and a `/rerank` route for cross-encoder rerankers that reorder retrieved candidates by relevance to the query.

## Practical Notes

- **Use the same model and settings for indexing and querying.** Vectors from different models, or from the same model with different normalization or prompt prefixes, are not comparable.
- **Respect the model's input limit.** Inputs longer than the maximum sequence length are truncated or rejected depending on configuration, so chunk documents sensibly.
- **Check prefix conventions.** Some embedding models expect task prefixes such as "query:" and "passage:", which you must add yourself.

TEI pairs naturally with a vector store such as [Qdrant](introduction-to-qdrant), [pgvector](introduction-to-pgvector), or [Weaviate](introduction-to-weaviate). For its generation counterpart, see [Text Generation Inference](introduction-to-text-generation-inference), and for the models themselves, see [sentence transformers](../nlp-llm/sentence-transformers).
