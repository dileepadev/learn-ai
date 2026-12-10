---
title: BLEU, ROUGE, and BERTScore - Measuring Generated Text Against References
description: Understand how BLEU, ROUGE, and BERTScore compare generated text with reference text, what each one misses, and how to report the scores responsibly.
---

When a model translates or summarizes, there is no single correct answer to check against. Reference-based metrics give an automatic score by comparing the output with one or more texts written by people. They are cheap and repeatable, but each measures only part of what makes text good.

## BLEU

BLEU was designed for machine translation. It measures **precision**: how many of the word sequences (n-grams) in the output also appear in the reference, usually for lengths 1 to 4. A **brevity penalty** lowers the score of outputs that are too short, because a very short output could otherwise reach high precision easily.

BLEU is meant for a whole test set. Scores for a single sentence are noisy, and without smoothing a sentence with no matching 4-gram scores zero.

## ROUGE

ROUGE was designed for summarization and leans toward **recall**: how much of the reference is covered by the output.

- **ROUGE-1 and ROUGE-2** count shared single words and word pairs.
- **ROUGE-L** uses the longest common subsequence, which rewards matching word order without requiring the words to be adjacent.

Most tools report precision, recall, and F1 for each variant, so say which one you are quoting.

## BERTScore

BLEU and ROUGE only count matching words, so "the film was great" and "the movie was excellent" score poorly against each other. BERTScore compares **contextual embeddings** instead. Each token is matched to its most similar token in the other text, and the similarities are combined into precision, recall, and F1. It handles paraphrase better, but it is slower and depends on the model used for the embeddings.

## Example

```python
import sacrebleu
from rouge_score import rouge_scorer

outputs = ["The cat sat on the mat."]
references = ["A cat was sitting on the mat."]

print(sacrebleu.corpus_bleu(outputs, [references]).score)

scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
print(scorer.score(references[0], outputs[0]))
```

`sacrebleu` fixes the tokenization, which matters because different tokenization alone can change a BLEU score.

## What They Miss

- **Facts.** Changing "increased" to "decreased" barely changes any of these scores, yet reverses the meaning.
- **Valid alternatives.** A good answer that differs from the reference is punished, particularly with only one reference.
- **Usefulness, tone, and coherence** over a long text.

## Good Practice

Use these metrics to compare versions of a system on the same test set, not as an absolute grade. Do not compare scores across datasets, languages, or tools. Report the exact metric and settings, and read a sample of outputs yourself. For open-ended tasks, add human review or a [model acting as a judge](../tools-frameworks/llm-as-a-judge).

## Related Topics

See [text summarization](text-summarization) and [machine translation](machine-translation) for the tasks these metrics were built for, and [perplexity](language-model-perplexity) for a metric that needs no reference text.
