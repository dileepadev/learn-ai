/**
 * @typedef {{ title: string, description: string, section: string, href: string }} SearchEntry
 */

/**
 * Every word must appear in the title, description or section. Title matches come first.
 * @param {SearchEntry[]} entries
 * @param {string} query
 */
export function searchDocs(entries, query) {
  const phrase = query.trim().toLowerCase();
  const words = phrase.split(/\s+/).filter(Boolean);

  if (words.length === 0) {
    return [];
  }

  return entries
    .map((entry) => ({ entry, score: scoreOf(entry, phrase, words) }))
    .filter(({ score }) => score > 0)
    .sort((a, b) => b.score - a.score || a.entry.title.localeCompare(b.entry.title))
    .map(({ entry }) => entry);
}

function scoreOf(entry, phrase, words) {
  const title = entry.title.toLowerCase();
  const rest = `${entry.description} ${entry.section}`.toLowerCase();
  let score = 0;

  for (const word of words) {
    if (startsWord(title, word)) score += 6;
    else if (title.includes(word)) score += 3;
    else if (rest.includes(word)) score += 1;
    else return 0;
  }

  if (title === phrase) score += 20;
  else if (title.startsWith(phrase)) score += 10;
  else if (startsWord(title, phrase)) score += 5;

  return score;
}

function startsWord(text, word) {
  for (let at = text.indexOf(word); at !== -1; at = text.indexOf(word, at + 1)) {
    if (at === 0 || /[^\p{L}\p{N}]/u.test(text[at - 1])) return true;
  }

  return false;
}
