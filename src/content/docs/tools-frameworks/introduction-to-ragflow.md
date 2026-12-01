---
title: Introduction to RAGFlow - Document-Understanding-Centered RAG Engine
description: Learn how RAGFlow combines layout-aware document parsing, template-based chunking, and cited answers into a self-hosted retrieval-augmented generation platform.
---

RAGFlow is an open-source retrieval-augmented generation (RAG) engine that puts document understanding at the center. The quality of a RAG system is capped by the quality of its ingestion: if a PDF's tables, columns, and headings are flattened into scrambled text, no retriever or model can recover the meaning. RAGFlow focuses on parsing documents in a way that preserves their structure.

## What It Provides

- **Deep document parsing**: layout analysis that recognizes titles, paragraphs, tables, figures, and multi-column pages, with OCR for scanned documents, across formats such as PDF, Word, slides, spreadsheets, images, and web pages.
- **Template-based chunking**: different chunking strategies for different document types (papers, laws, resumes, manuals, tables), instead of one fixed-size splitter for everything.
- **Visible chunks**: you can inspect and edit how a document was chunked, which makes retrieval problems much easier to diagnose.
- **Cited answers**: responses reference the source passages they are based on, so users can verify claims.
- **Hybrid retrieval and reranking**: combines keyword and vector search with reranking to improve relevance.
- **Agents and workflows**: a visual canvas for building multi-step flows around retrieval.

## Deployment

RAGFlow is self-hosted, typically with Docker Compose, and runs several supporting services including a document and vector store, a relational database, object storage, and a cache. Plan for significant memory and disk, and run it behind authentication and TLS if it is exposed beyond a trusted network. You configure the chat and embedding models it uses, which can be hosted APIs or local models served by tools like [Ollama](introduction-to-ollama).

## Typical Workflow

1. Create a **knowledge base** and choose a chunking template.
2. Upload documents and wait for parsing, then inspect the resulting chunks.
3. Create an assistant linked to the knowledge base and tune retrieval settings such as top-k, similarity threshold, and reranking.
4. Test with real questions, check citations, and iterate on chunking.

## Considerations

Parsing is compute-heavy, so ingesting large corpora takes time. Citations reduce but do not eliminate hallucination, so evaluate answer faithfulness with tools such as [RAGAS](introduction-to-ragas) on a representative question set. Document access controls matter: make sure users can only retrieve what they are allowed to see. For lighter-weight parsing libraries to use in your own pipeline, see [Docling](introduction-to-docling) and [Unstructured](introduction-to-unstructured).
