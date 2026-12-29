# Learn AI

A comprehensive collection of notes, tutorials, and resources on learning Artificial Intelligence.

**Read it here: [dileepadev.github.io/learn-ai](https://dileepadev.github.io/learn-ai/)**

## What Is Inside

More than 1,100 articles in ten sections. Each section has a landing page that suggests where to start and lists every article in it.

| Section | Covers |
| --- | --- |
| [Introduction to AI](https://dileepadev.github.io/learn-ai/introduction/) | What AI is, its history, and where it is used |
| [Machine Learning](https://dileepadev.github.io/learn-ai/machine-learning/) | Algorithms, evaluation, and feature engineering |
| [Deep Learning](https://dileepadev.github.io/learn-ai/deep-learning/) | Neural networks, architectures, and training |
| [NLP & LLMs](https://dileepadev.github.io/learn-ai/nlp-llm/) | Language processing, from tokenization to LLMs |
| [Computer Vision](https://dileepadev.github.io/learn-ai/computer-vision/) | Detection, segmentation, video, and 3D |
| [Generative AI](https://dileepadev.github.io/learn-ai/generative-ai/) | LLMs, diffusion models, RAG, and agents |
| [Reinforcement Learning](https://dileepadev.github.io/learn-ai/reinforcement-learning/) | Agents that learn from rewards |
| [AI Ethics & Governance](https://dileepadev.github.io/learn-ai/ai-ethics-governance/) | Fairness, privacy, safety, and regulation |
| [Tools & Frameworks](https://dileepadev.github.io/learn-ai/tools-frameworks/) | Libraries and platforms for building AI |
| [General](https://dileepadev.github.io/learn-ai/general/) | Building and running AI applications |

## Run It Locally

You need [Node.js](https://nodejs.org/) 22.23.4 or later.

```bash
npm install
npm run dev
```

| Command | What it does |
| --- | --- |
| `npm run dev` | Starts the site at `http://localhost:4321/learn-ai/` |
| `npm test` | Runs the unit tests |
| `npm run build` | Builds the site into `dist/` |
| `npm run check:site` | Checks the built site for broken links, maths errors, repeated titles, and oversized pages |

## Add an Article

Create a Markdown file in the matching folder under `src/content/docs/`. It appears in the sidebar, search, and section page by itself.

```md
---
title: "Your Article Title"
description: "One sentence that says what the article covers."
---

Start with the text. The title above is already shown as the page heading.
```

- Link to other articles by relative path, such as `[LoRA](../deep-learning/lora-low-rank-adaptation.md)`.
- Write maths with `$...$` in a sentence and `$$...$$` for a separate line.
- Write prices as `\$5`, so that two prices in one paragraph are not read as maths.

## Contributing

Contributions are welcome! Please read the [Contributing Guide](CONTRIBUTING.md) and follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Disclaimer

> [!IMPORTANT]
> This repository is for educational purposes only. Content may contain errors or become outdated. Always verify information and use your own judgment when applying AI concepts.

## License

[MIT](LICENSE)

## Last Updated
Wed Jul 29 11:08:36 PM +0530 2026
