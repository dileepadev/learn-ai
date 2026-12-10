---
title: Entity Linking - Connecting Names in Text to a Knowledge Base
description: Learn how entity linking resolves ambiguous names to unique records through mention detection, candidate generation, and disambiguation.
---

Named entity recognition can tell you that "Jordan" is a name. It cannot tell you whether the text means the country, the basketball player, or the river. **Entity linking** answers that question by connecting each mention to a unique record in a knowledge base such as Wikidata, or in your own product or customer database.

## The Three Stages

1. **Mention detection** finds the parts of the text that may refer to an entity. This is usually [named entity recognition](named-entity-recognition).
2. **Candidate generation** collects the records the mention could refer to, using known aliases, fuzzy matching, or vector search. The correct record must be in this list, because later stages cannot recover it.
3. **Disambiguation** ranks the candidates using the surrounding text and picks one, or decides that none fits.

## A Small Example

```python
aliases = {
    "jordan": [
        ("country", "Middle East kingdom with its capital in Amman"),
        ("athlete", "American basketball player for the Chicago Bulls"),
    ]
}

def link(mention, context):
    words = set(context.lower().split())
    candidates = aliases.get(mention.lower(), [])
    scored = [(len(words & set(text.lower().split())), key) for key, text in candidates]
    best = max(scored, default=(0, None))
    return best[1] if best[0] > 0 else None

print(link("Jordan", "Jordan scored 40 points for the Chicago Bulls"))  # athlete
print(link("Jordan", "Jordan called me yesterday"))                     # None
```

Counting shared words is far too simple for real use, but the structure is the same in larger systems. They replace the word overlap with embeddings: a **bi-encoder** compares the mention with thousands of entity descriptions quickly, and a **cross-encoder** reads the best few more carefully.

## Entities That Are Not in the Knowledge Base

Many mentions have no matching record, such as a private person or a new company. A linker needs a way to answer "no match", often called **NIL**, usually through a score threshold. Without it, every unknown name is forced onto a wrong record, and those errors look confident.

## Useful Signals

- **Prior probability**: how often a name refers to each entity in general.
- **Context**: how well the surrounding text fits the entity's description.
- **Coherence**: entities in one document tend to be related, so a text that mentions Amman makes the country more likely.

## Where It Is Used

- Building and updating knowledge graphs from documents.
- Search that understands "Apple" the company and "apple" the fruit.
- Merging records about the same customer or supplier.
- Giving a RAG system exact records instead of loosely similar passages.

## Measuring It

Report candidate recall separately from final accuracy. If the right record is missing from the candidates a tenth of the time, no disambiguation model can exceed 90% accuracy. Test on ambiguous names and on mentions with no match, since common, unambiguous names make the results look better than they are.

## Related Topics

See [word sense disambiguation](word-sense-disambiguation) for the same problem with ordinary words, [coreference resolution](coreference-resolution) for linking mentions within a text, and [relation extraction](relation-extraction) for the step that often follows.
