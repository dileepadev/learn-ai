export const CATEGORY_LABELS: Record<string, string> = {
  introduction: "Introduction to AI",
  "machine-learning": "Machine Learning",
  "deep-learning": "Deep Learning",
  "nlp-llm": "NLP & LLMs",
  "computer-vision": "Computer Vision",
  "generative-ai": "Generative AI",
  "reinforcement-learning": "Reinforcement Learning",
  "ai-ethics-governance": "AI Ethics & Governance",
  "tools-frameworks": "Tools & Frameworks",
  general: "General",
};

export const CATEGORY_DESCRIPTIONS: Record<string, string> = {
  introduction:
    "Start your journey here. Learn what Artificial Intelligence is, its history, and its core concepts.",
  "machine-learning":
    "Dive into the fundamentals of Machine Learning, including supervised and unsupervised learning algorithms, model evaluation, and feature engineering.",
  "deep-learning":
    "Explore neural networks, backpropagation, CNNs for image processing, and RNNs for sequence data.",
  "nlp-llm":
    "Natural language processing and large language models — from tokenization to modern LLM architectures.",
  "computer-vision":
    "Teach machines to see — image segmentation, object detection, pose estimation, and more.",
  "generative-ai":
    "Learn about Large Language Models (LLMs), Transformers, Diffusion models, and how to build applications using them.",
  "reinforcement-learning":
    "Agents that learn by doing — reward signals, policy optimization, and RLHF.",
  "ai-ethics-governance":
    "Bias, fairness, safety, and the policy landscape shaping how AI gets built and deployed.",
  "tools-frameworks":
    "Get hands-on with popular AI tools and frameworks like PyTorch, TensorFlow, Scikit-learn, and Hugging Face.",
  general: "Miscellaneous notes that don't fit neatly into a single category.",
};

export const CATEGORY_ORDER = Object.keys(CATEGORY_LABELS);

/** Astro drops `/index`, so a section page such as `nlp-llm/index.md` has the id `nlp-llm`. */
export function isSectionPage(id: string) {
  return !id.includes("/");
}

export function categoryOf(id: string) {
  return id.split("/")[0];
}

export function labelFor(category: string) {
  return CATEGORY_LABELS[category] ?? category;
}

/** The trailing slash matches the built files, which saves a redirect on GitHub Pages. */
export function docHref(id: string) {
  return `${import.meta.env.BASE_URL.replace(/\/$/, "")}/${id}/`;
}

interface Doc {
  id: string;
  data: { title: string };
}

export interface Section<T extends Doc> {
  category: string;
  label: string;
  /** The section page first, then the articles by title. */
  docs: T[];
  articleCount: number;
}

export function groupBySection<T extends Doc>(docs: T[]): Section<T>[] {
  const groups = new Map<string, T[]>();

  for (const doc of docs) {
    const category = categoryOf(doc.id);
    groups.set(category, [...(groups.get(category) ?? []), doc]);
  }

  const known = CATEGORY_ORDER.filter((category) => groups.has(category));
  const other = [...groups.keys()].filter((category) => !CATEGORY_ORDER.includes(category)).sort();

  return [...known, ...other].map((category) => {
    const sorted = groups
      .get(category)!
      .sort(
        (a, b) =>
          Number(isSectionPage(b.id)) - Number(isSectionPage(a.id)) ||
          a.data.title.localeCompare(b.data.title),
      );

    return {
      category,
      label: labelFor(category),
      docs: sorted,
      articleCount: sorted.filter((doc) => !isSectionPage(doc.id)).length,
    };
  });
}
