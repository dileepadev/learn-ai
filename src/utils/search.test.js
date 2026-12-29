import test from 'node:test';
import assert from 'node:assert/strict';

import { searchDocs } from './search.js';

const entry = (title, description = '', section = 'Deep Learning') => ({
  title,
  description,
  section,
  href: `/${title}/`,
});
const titles = (entries, query) => searchDocs(entries, query).map((result) => result.title);

test('searchDocs ranks title matches above description matches', () => {
  const entries = [
    entry('Optimizers', 'How attention is trained'),
    entry('Flash Attention'),
    entry('Attention Mechanisms'),
    entry('Attention'),
  ];

  assert.deepEqual(titles(entries, 'attention'), [
    'Attention',
    'Attention Mechanisms',
    'Flash Attention',
    'Optimizers',
  ]);
});

test('searchDocs needs every word to match', () => {
  const entries = [entry('Graph RAG', '', 'Generative AI'), entry('Graph Transformers')];

  assert.deepEqual(titles(entries, 'graph rag'), ['Graph RAG']);
  assert.deepEqual(titles(entries, 'graph generative'), ['Graph RAG']);
  assert.deepEqual(titles(entries, '   '), []);
  assert.deepEqual(titles(entries, 'c++ ('), []);
});
