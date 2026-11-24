---
title: Introduction to Firecrawl - Turning Websites Into LLM-Ready Data
description: Learn how Firecrawl scrapes, crawls, and extracts web content as clean markdown or structured data for RAG pipelines and AI agents.
---

Firecrawl is a web data API (with an open-source core) that converts web pages into formats that language models handle well. Raw HTML is noisy: navigation, scripts, ads, and layout markup bury the content you want and waste tokens. Firecrawl fetches pages, renders JavaScript-heavy sites, strips the clutter, and returns clean markdown or structured data.

## Main Operations

- **Scrape**: fetch a single URL and return its content as markdown, HTML, or other formats, optionally with screenshots or links.
- **Crawl**: start from a URL, follow links across a site, and return content for many pages.
- **Map**: quickly list the URLs on a site without scraping every page, useful for deciding what to crawl.
- **Extract**: pull structured data from pages according to a schema or prompt, with an LLM doing the extraction.
- **Search**: search the web and return full page content for the results.

## Example

```python
from firecrawl import Firecrawl

firecrawl = Firecrawl(api_key="YOUR_API_KEY")

doc = firecrawl.scrape("https://example.com/docs/getting-started", formats=["markdown"])
print(doc.markdown)
```

The Python and JavaScript SDK method names and response shapes have changed between versions, so confirm them against the current documentation. The service can also be reached over plain HTTP, and self-hosting the open-source version is possible if you prefer to run it on your own infrastructure.

## Typical Uses

- **RAG ingestion**: crawl a documentation site, chunk the markdown, embed it, and load it into a vector database such as [Qdrant](introduction-to-qdrant) or [Chroma](introduction-to-chromadb).
- **Agent tools**: give an agent the ability to read live web pages, often through an MCP server (see [Model Context Protocol](introduction-to-mcp)).
- **Dataset building**: gather domain text for evaluation or fine-tuning, subject to licensing.

## Responsible Use

Scraping carries legal and ethical obligations. Check a site's terms of service and `robots.txt`, respect rate limits, avoid collecting personal data you have no basis to process, and be careful about copyright when using scraped content for training, as discussed in [AI and copyright law](../ai-ethics-governance/ai-and-copyright-law).

Treat fetched content as **untrusted input**. Web pages can contain prompt injection text aimed at the agent reading them, so do not let scraped content trigger privileged actions without safeguards. For general document parsing beyond web pages, see [Unstructured](introduction-to-unstructured) and [Docling](introduction-to-docling).
