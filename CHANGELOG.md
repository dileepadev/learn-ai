# Changelog

All notable changes to this project are documented in this file.

Changes are organized into the following categories:

- **Added:** New features or functionality introduced to the project.
- **Changed:** Modifications to existing functionality that do not add new features.
- **Fixed:** Bug fixes that resolve issues or correct unintended behavior.
- **Removed:** Features or components that have been removed from the project.

## [Unreleased]

- Changes for the next release are available in development branches.

## [v1.0.0] - 2026-12-31

First stable release: more than 1,100 articles in ten sections, published at [dileepadev.github.io/learn-ai](https://dileepadev.github.io/learn-ai/).

### Added - v1.0.0

- Search across every article by title, description, and section, on the home page, article pages, and the 404 page.
- Landing pages for NLP & LLMs, Computer Vision, Reinforcement Learning, AI Ethics & Governance, and General, which returned 404 before.
- A full article list on every section page.
- Rendered equations, using KaTeX. About 360 articles showed raw LaTeX before.
- A 404 page, a sitemap, canonical links, and link preview tags.
- A site checker (`npm run check:site`) for broken links, maths errors, repeated titles, and oversized pages.
- A workflow that tests, builds, and checks every pull request. The deploy workflow runs the same checks before publishing.
- Instructions in the README for running the site and adding an article.

### Changed - v1.0.0

- Pages are about 65 KB on average, down from about 600 KB. The sidebar lists the current section instead of every article, and the built site went from 680 MB to 82 MB.
- The sidebar opens at the current article.
- The home page shows the sections and their sizes instead of the Astro starter image, and the site has its own icon.
- The theme follows the system setting until a visitor chooses one.
- Upgraded to Astro 7. Node.js 22.23.4 or later is now required.

### Fixed - v1.0.0

- Section landing pages were filed under General, with the wrong breadcrumb.
- Broken links on the Generative AI, Machine Learning, and AI ethics pages.
- Prices shown as equations, and equations with syntax errors or missing symbols.
- The model distillation article ended partway through and made incorrect claims about how some models were trained.
- Two diagrams that showed as source code.
- Page titles that appeared twice in 47 articles.

### Removed - v1.0.0

- The unused Astro starter image.

<!-- e.g., -->
<!-- Unreleased -->
<!-- v2.0.0 -->
<!-- v1.0.0 -->
<!-- v0.0.1 -->

[Unreleased]: https://github.com/dileepadev/learn-ai/branches
[v1.0.0]: https://github.com/dileepadev/learn-ai/releases/tag/v1.0.0
