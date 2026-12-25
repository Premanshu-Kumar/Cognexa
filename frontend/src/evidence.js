// Finds which retrieved passages an answer rests on, by comparing words.
// It points the reader to the closest sentences; it does not prove the answer.

const STOPWORDS = new Set(
  ("a an and any are as at be been before but by can cannot do does for from has have how if in into " +
    "is it its may more must no not of on or other should so such than that the their them then there " +
    "these they this to up was were what when which who will with within you your").split(" "),
);

// A sentence must share this much with the answer: a few words, or a figure
// and its subject, and a fair part of what it says
const MIN_SCORE = 4;
const MIN_SHARE = 0.4;
// Besides the best sentence, mark those at least half as good, and shorter
// ones that the answer covers almost fully
const FULL_SHARE = 0.6;
// A title at the top of a page: a short first line that isn't a sentence
const TITLE = /^\s*([^\n]{1,80}[^\n.!?,;:])\n(?=\s*\p{Lu})/u;

function words(text) {
  const plain = text
    .normalize("NFKC")
    .toLowerCase()
    .replace(/(?<=\d),(?=\d)/g, "");
  const found = plain.match(/[\p{L}\p{N}]+/gu) || [];
  return new Set(
    found
      .filter((word) => !STOPWORDS.has(word) && (word.length > 2 || /\d/.test(word)))
      .map((word) => (word.length > 4 ? word.replace(/(ing|ed|es|s)$/, "") : word)),
  );
}

const weight = (word) => (/\d/.test(word) ? 2 : 1);
const total = (list) => list.reduce((sum, word) => sum + weight(word), 0);

export function splitSentences(text) {
  return text
    .replace(TITLE, "$1\n\n")
    .split(/\n\s*\n/)
    .flatMap((paragraph) =>
      paragraph.replace(/\s+/g, " ").trim().split(/(?<=[.!?]["”)]?)\s+(?=["“(]?[\p{Lu}\d])/u),
    )
    .filter(Boolean);
}

function scorePassage(text, answerWords) {
  const sentences = splitSentences(text).map((sentence, i, { length }) => {
    // A title says what the page is about, not what the answer rests on
    if (i === 0 && length > 1 && TITLE.test(`${sentence}\nA`)) {
      return { text: `${sentence}\n`, score: 0 };
    }
    const all = [...words(sentence)];
    const score = total(all.filter((word) => answerWords.has(word)));
    const share = score / total(all);
    const matches = score >= MIN_SCORE && share >= MIN_SHARE;
    return { text: sentence, score: matches ? score : 0, full: matches && share >= FULL_SHARE };
  });
  return { sentences, best: Math.max(0, ...sentences.map((s) => s.score)) };
}

// The matching sentences with one more on each side, as {text, marked} parts.
// Neighbours that are both marked are joined into one part.
function excerpt({ sentences, best }) {
  const marked = sentences.map((s) => s.full || (s.score > 0 && s.score >= best / 2));
  const first = marked.indexOf(true);
  const last = marked.lastIndexOf(true);
  const parts = [];
  for (let i = Math.max(0, first - 1); i < Math.min(sentences.length, last + 2); i++) {
    const previous = parts[parts.length - 1];
    if (previous?.marked === marked[i]) previous.text += ` ${sentences[i].text}`;
    else parts.push({ text: sentences[i].text, marked: marked[i] });
  }
  return parts;
}

const pageKey = ({ metadata: { document_id: id, source, page = null } }) =>
  JSON.stringify([id || source, page]);

/**
 * Split retrieved chunks into pages that match the answer, best first, and
 * the other pages that were searched.
 */
export function findEvidence(answer, chunks) {
  const answerWords = words(answer);
  const pages = new Map();
  for (const chunk of chunks) {
    const { source, page = null } = chunk.metadata;
    const key = pageKey(chunk);
    const passage = scorePassage(chunk.text, answerWords);
    const known = pages.get(key);
    if (!known || passage.best > known.passage.best) {
      pages.set(key, { key, source, page, passage });
    }
  }

  const all = [...pages.values()].sort((a, b) => b.passage.best - a.passage.best);
  const top = all[0]?.passage.best || 0;
  const matching = all.filter((p) => p.passage.best > 0 && p.passage.best >= top / 2);
  return {
    matching: matching.map(({ key, source, page, passage }) => ({
      key,
      source,
      page,
      parts: excerpt(passage),
    })),
    searched: all
      .filter((p) => !matching.includes(p))
      .map(({ key, source, page }) => ({ key, source, page })),
  };
}

/**
 * The best search results as plain passages, for when there is no answer to
 * compare them with. Chunks arrive best first.
 */
export function closestPages(chunks, count = 2) {
  const { searched } = findEvidence("", chunks);
  return {
    matching: searched.slice(0, count).map((page) => {
      const { text } = chunks.find((chunk) => pageKey(chunk) === page.key);
      const { sentences } = scorePassage(text, new Set());
      return { ...page, parts: [{ text: sentences.map((s) => s.text).join(" "), marked: false }] };
    }),
    searched: searched.slice(count),
  };
}

export const pageLabel = ({ source, page }) => (page ? `${source}, page ${page}` : source);
