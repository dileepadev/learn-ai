// Checks the built site in dist/: internal links, headings, maths and page size.
import { readdirSync, readFileSync, existsSync, statSync } from 'node:fs';
import path from 'node:path';

const DIST = 'dist';
const BASE = '/learn-ai';
const MAX_PAGE_KB = 600;

if (!existsSync(DIST)) {
  console.error('dist/ is missing. Run `npm run build` first.');
  process.exit(1);
}

const pages = readdirSync(DIST, { recursive: true })
  .filter((file) => file.endsWith('.html'))
  .map((file) => path.join(DIST, file));
const problems = [];
const targets = new Map();
const linkCache = new Map();

const idsOf = (html) => new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1]));

function resolveTarget(pathname) {
  if (!linkCache.has(pathname)) {
    const file = path.join(DIST, decodeURI(pathname.slice(BASE.length)));
    const candidates = [file, path.join(file, 'index.html')];
    linkCache.set(
      pathname,
      candidates.find((candidate) => existsSync(candidate) && statSync(candidate).isFile()),
    );
  }

  return linkCache.get(pathname);
}

const fragments = [];

for (const page of pages) {
  const html = readFileSync(page, 'utf8');
  const report = (message) => problems.push(`${path.relative(DIST, page)}: ${message}`);
  // Code samples may contain anything, so look at the markup around them.
  const markup = html.replace(/<pre[\s\S]*?<\/pre>/g, '').replace(/<script[\s\S]*?<\/script>/g, '');

  targets.set(page, idsOf(html));

  const h1Count = markup.match(/<h1[\s>]/g)?.length ?? 0;
  if (h1Count !== 1) report(`has ${h1Count} h1 headings`);
  if (/katex-error/.test(markup)) {
    report(`maths error: ${markup.match(/katex-error"[^>]*title="([^"]*)"/)?.[1]}`);
  }
  for (const [, source] of markup.matchAll(/x-tex">([^<]*)<\/annotation>/g)) {
    // Two prices on one line, such as "$5 to $10", are read as maths unless written as \$5.
    if (/^[\d.,]+(?:\s*[–—]|\s+[a-z]{2,}\s)/i.test(source)) {
      report(`price read as maths, escape its dollar signs: ${source.slice(0, 40)}`);
    }
  }
  if (markup.replace(/<[^>]*>/g, '').includes('$$')) report('has unrendered $$ maths');

  const sizeKb = Math.round(Buffer.byteLength(html) / 1024);
  if (sizeKb > MAX_PAGE_KB) report(`is ${sizeKb} KB, over the ${MAX_PAGE_KB} KB limit`);

  const urls = new Set([...markup.matchAll(/\s(?:href|src)="([^"]+)"/g)].map((match) => match[1]));

  for (const url of urls) {
    if (/^(?:[a-z][a-z\d+.-]*:|\/\/)/i.test(url)) continue;

    const [withoutHash, hash] = url.split('#');
    const pathname = withoutHash.split('?')[0];

    if (pathname && !pathname.startsWith(`${BASE}/`)) {
      report(`link leaves the site base: ${url}`);
      continue;
    }

    const target = pathname ? resolveTarget(pathname) : page;
    if (!target) report(`broken link: ${url}`);
    else if (hash && target.endsWith('.html')) fragments.push({ report, target, hash, url });
  }
}

for (const { report, target, hash, url } of fragments) {
  if (!targets.get(target)?.has(decodeURIComponent(hash))) report(`missing anchor: ${url}`);
}

if (problems.length > 0) {
  console.error(problems.slice(0, 100).join('\n'));
  console.error(`\n${problems.length} problems in ${pages.length} pages.`);
  process.exit(1);
}

console.log(`${pages.length} pages checked, no problems.`);
