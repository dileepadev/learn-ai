import test from 'node:test';
import assert from 'node:assert/strict';

import { remarkDisplayMath, remarkDropLeadingTitle } from './remarkArticle.js';

const math = (offset) => ({ type: 'inlineMath', position: { start: { offset } } });

test('remarkDisplayMath marks only double-dollar maths as display', () => {
  const value = '$$x$$ and $y$';
  const block = math(0);
  const inline = math(10);
  const tree = { type: 'root', children: [{ type: 'paragraph', children: [block, inline] }] };

  remarkDisplayMath()(tree, { value });

  assert.deepEqual(block.data.hProperties.className, ['language-math', 'math-display']);
  assert.equal(inline.data, undefined);
});

test('remarkDropLeadingTitle removes an opening h1 and nothing else', () => {
  const h1 = { type: 'heading', depth: 1, children: [] };
  const h2 = { type: 'heading', depth: 2, children: [] };
  const withTitle = { type: 'root', children: [h1, h2] };
  const without = { type: 'root', children: [h2] };

  remarkDropLeadingTitle()(withTitle);
  remarkDropLeadingTitle()(without);

  assert.deepEqual(withTitle.children, [h2]);
  assert.deepEqual(without.children, [h2]);
});
