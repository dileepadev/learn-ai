/**
 * Renders `$$...$$` as a centred block even when it is written on one line.
 * remark-math only does this by itself when the `$$` fences are on their own lines.
 */
export function remarkDisplayMath() {
  return (tree, file) => {
    const source = String(file.value ?? '');

    walk(tree, (node) => {
      const start = node.position?.start?.offset;

      if (node.type !== 'inlineMath' || start === undefined || !source.startsWith('$$', start)) {
        return;
      }

      node.data = {
        ...node.data,
        hProperties: { className: ['language-math', 'math-display'] },
      };
    });
  };
}

/** The page layout prints the frontmatter title, so an opening `# Title` would repeat it. */
export function remarkDropLeadingTitle() {
  return (tree) => {
    const [first] = tree.children;

    if (first?.type === 'heading' && first.depth === 1) {
      tree.children.shift();
    }
  };
}

export function walk(root, visit) {
  const nodes = [root];

  while (nodes.length > 0) {
    const node = nodes.pop();
    visit(node);

    if (Array.isArray(node.children)) {
      nodes.push(...node.children);
    }
  }
}
