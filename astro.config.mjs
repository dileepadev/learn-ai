// @ts-check
import { defineConfig } from 'astro/config';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { unified } from '@astrojs/markdown-remark';
import sitemap from '@astrojs/sitemap';
import tailwindcss from '@tailwindcss/vite';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';

import { remarkDisplayMath, remarkDropLeadingTitle, walk } from './src/plugins/remarkArticle.js';
import { getDocDirectory, rewriteDocLink } from './src/utils/rewriteDocLinks.js';

const site = 'https://dileepadev.github.io';
const base = '/learn-ai';
const docsRoot = path.join(
  path.dirname(fileURLToPath(import.meta.url)),
  'src',
  'content',
  'docs',
);

function rewriteInternalDocLinks() {
  return (tree, file) => {
    const currentDir = getDocDirectory(file.path, docsRoot);

    if (!currentDir) {
      return;
    }

    walk(tree, (node) => {
      if (node.type === 'link' && typeof node.url === 'string') {
        node.url = rewriteDocLink(node.url, currentDir, base);
      }
    });
  };
}

// https://astro.build/config
export default defineConfig({
  site,
  base,
  compressHTML: true,
  integrations: [sitemap()],
  markdown: {
    processor: unified({
      remarkPlugins: [
        remarkMath,
        remarkDisplayMath,
        remarkDropLeadingTitle,
        rewriteInternalDocLinks,
      ],
      rehypePlugins: [rehypeKatex],
    }),
  },
  vite: {
    plugins: [tailwindcss()],
  },
});
