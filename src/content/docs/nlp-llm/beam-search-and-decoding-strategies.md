---
title: Beam Search and Decoding Strategies - How Language Models Choose the Next Token
description: Compare greedy decoding, beam search, and sampling methods, and learn which decoding strategy suits translation, summarization, code, and open-ended text.
---

A language model does not produce text directly. At each step it produces a probability for every token in its vocabulary, and a **decoding strategy** decides which token to use. The same model can sound repetitive, creative, or incoherent depending on that choice.

## Greedy Decoding

Greedy decoding always takes the most probable token. It is fast and simple, but it can miss better sentences: a slightly less likely first word may lead to a much more likely continuation. Greedy output also tends to fall into loops in long text.

## Beam Search

Beam search keeps the best `k` partial sequences, called beams, instead of only one. At each step it extends every beam, scores the results by their total log probability, and keeps the top `k` again.

```python
import math

def beam_search(next_probs, start, end, k=3, max_len=20):
    beams = [([start], 0.0)]
    finished = []
    for _ in range(max_len):
        candidates = []
        for tokens, score in beams:
            for token, p in next_probs(tokens).items():
                candidates.append((tokens + [token], score + math.log(p)))
        candidates.sort(key=lambda c: c[1], reverse=True)
        beams = []
        for tokens, score in candidates[:k]:
            (finished if tokens[-1] == end else beams).append((tokens, score))
        if not beams:
            break
    # Divide by length so that longer sequences are not punished
    return max(finished or beams, key=lambda c: c[1] / len(c[0]))
```

Adding log probabilities makes long sequences score lower, so implementations usually apply a **length penalty**, as the last line does.

Beam search works well when there is a narrow range of correct outputs, such as translation or speech recognition. It works poorly for open-ended writing, where the most probable text is often bland and repetitive.

## Sampling Methods

Sampling draws the next token at random from the model's distribution, usually after reshaping it:

- **Temperature** sharpens the distribution below 1 and flattens it above 1.
- **Top-k** keeps only the `k` most probable tokens.
- **Top-p**, or nucleus sampling, keeps the smallest set of tokens whose probabilities add up to `p`, so the set grows when the model is unsure.
- **Min-p** drops tokens whose probability is below a fraction of the top token's probability.

## Choosing a Strategy

| Task | Reasonable starting point |
| --- | --- |
| Translation, speech recognition | Beam search with a small beam |
| Extraction, classification | Greedy decoding |
| Code | Greedy or low-temperature sampling |
| Chat and creative writing | Top-p sampling with a moderate temperature |

These are starting points, so compare them on your own examples. A larger beam is not always better: in translation, quality can drop as the beam grows, because very short outputs can score too well.

## Related Topics

For the effect of temperature in more detail see [temperature and sampling](../general/temperature-sampling). To force output into a fixed format see [constrained decoding](../generative-ai/constrained-decoding), and to make decoding faster see [speculative decoding](../generative-ai/speculative-decoding).
