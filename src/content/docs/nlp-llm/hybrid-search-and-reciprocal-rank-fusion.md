---
title: Hybrid Search and Reciprocal Rank Fusion - Combining Keyword and Vector Retrieval
description: Learn why keyword and vector search fail on different queries, and how reciprocal rank fusion merges their results without having to compare their scores.
---

Keyword search and vector search make different mistakes. **Hybrid search** runs both and merges the results, which often gives better retrieval than either one alone, especially in retrieval-augmented generation.

## Why Combine Them

- **Keyword search**, such as BM25, is strong on exact terms: product codes, error messages, names, and rare words. It misses documents that use different words for the same idea.
- **Vector search** is strong on meaning and paraphrase. It can miss an exact identifier, because two similar codes may have similar embeddings.

A query such as "how do I fix error E4012 when logging in" needs both: the exact code and the general meaning.

## The Score Problem

The two methods give scores on different scales. BM25 scores have no fixed upper limit, while cosine similarity lies between -1 and 1. Adding them directly lets one method dominate. Scores can be normalized first, but the result is sensitive to outliers and changes from query to query.

## Reciprocal Rank Fusion

Reciprocal rank fusion (RRF) ignores the scores and uses only the **position** of each document in each list. A document's fused score is the sum of `1 / (k + rank)` over the lists it appears in.

```python
from collections import defaultdict

def reciprocal_rank_fusion(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

keyword = ["doc3", "doc1", "doc7"]
vector = ["doc1", "doc5", "doc3"]
print(reciprocal_rank_fusion([keyword, vector]))
# ['doc1', 'doc3', 'doc5', 'doc7']
```

Documents found by both methods rise to the top. The constant `k` softens the gap between the first few positions, and 60 is the value used in the original paper and the usual default.

## Weighted Fusion

If you have labelled queries, a weighted sum of normalized scores can beat RRF, because it keeps the information about how strong each match was. Without labelled queries, RRF is a safer choice, since it has almost nothing to tune.

## Practical Tips

- **Retrieve more than you need** from each method, for example 50 results each, then fuse and cut.
- **Apply the same filters to both searches**, such as language or access rights. Otherwise fusion can bring back documents the user should not see.
- **Add a reranker** after fusion when accuracy matters more than latency.
- **Measure each part.** Compare keyword only, vector only, and hybrid on the same queries. Hybrid is not guaranteed to win on every dataset.

## Related Topics

See [BM25](bm25-lexical-retrieval) and [dense passage retrieval](dense-passage-retrieval) for the two halves, [cross-encoders and reranking](cross-encoders-and-reranking) for the next stage, and [retrieval evaluation metrics](information-retrieval-evaluation-metrics) for measuring the result.
