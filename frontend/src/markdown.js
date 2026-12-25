// Parses the small part of Markdown that LLMs use in answers into plain data,
// which Markdown.jsx turns into elements. Nothing is ever inserted as HTML.

const LIST_ITEM = /^(\s*)([-*•]|\d+[.)])\s+(.*)$/;
const TABLE_RULE = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

const cells = (line) =>
  line
    .trim()
    .replace(/^\||\|$/g, "")
    .split("|")
    .map((cell) => cell.trim());

// Nest items by their indentation
function buildList(items) {
  const [{ indent, ordered, start }] = items;
  const list = { type: "list", ordered, start, items: [] };
  for (let i = 0; i < items.length; i++) {
    const nested = [];
    while (i + 1 < items.length && items[i + 1].indent > indent) nested.push(items[++i]);
    const own = nested.length ? items[i - nested.length] : items[i];
    list.items.push({ text: own.text, children: nested.length ? buildList(nested) : null });
  }
  return list;
}

export function parseBlocks(source) {
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  const blocks = [];
  let paragraph = [];
  let items = [];

  const flush = () => {
    if (paragraph.length) blocks.push({ type: "paragraph", text: paragraph.join("\n") });
    if (items.length) blocks.push(buildList(items));
    paragraph = [];
    items = [];
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const item = line.match(LIST_ITEM);
    const heading = line.match(/^\s*#{1,6}\s+(.*?)\s*#*$/);

    if (/^\s*```/.test(line)) {
      flush();
      const code = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      blocks.push({ type: "code", text: code.join("\n") });
    } else if (line.includes("|") && TABLE_RULE.test(lines[i + 1] || "") && lines[i + 1].includes("|")) {
      flush();
      const header = cells(line);
      const rows = [];
      i++;
      while (i + 1 < lines.length && lines[i + 1].includes("|")) rows.push(cells(lines[++i]));
      blocks.push({ type: "table", header, rows });
    } else if (heading) {
      flush();
      blocks.push({ type: "heading", text: heading[1] });
    } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      flush();
    } else if (item) {
      if (paragraph.length) flush();
      const ordered = /\d/.test(item[2]);
      const indent = item[1].replace(/\t/g, "    ").length;
      if (items.length && indent <= items[0].indent && ordered !== items[0].ordered) flush();
      items.push({ indent, ordered, start: parseInt(item[2], 10) || 1, text: item[3] });
    } else if (!line.trim()) {
      // A blank line between items doesn't end the list
      const next = lines.slice(i + 1).find((l) => l.trim()) || "";
      if (!(items.length && (LIST_ITEM.test(next) || /^\s{2,}/.test(next)))) flush();
    } else if (items.length && /^\s+/.test(line)) {
      items[items.length - 1].text += `\n${line.trim()}`;
    } else {
      if (items.length) flush();
      paragraph.push(line.trim());
    }
  }
  flush();
  return blocks;
}

const INLINE = /`([^`]+)`|\*\*(.+?)\*\*|__(.+?)__|(?<![\w*])\*(?![\s*])(.+?)(?<!\s)\*(?![\w*])|<br\s*\/?>|\n/g;

export function parseInline(text) {
  const parts = [];
  let end = 0;
  for (const match of text.matchAll(INLINE)) {
    if (match.index > end) parts.push({ type: "text", text: text.slice(end, match.index) });
    const [whole, code, bold, bold2, italic] = match;
    if (code) parts.push({ type: "code", text: code });
    else if (bold || bold2) parts.push({ type: "strong", parts: parseInline(bold || bold2) });
    else if (italic) parts.push({ type: "em", parts: parseInline(italic) });
    else parts.push({ type: "break" });
    end = match.index + whole.length;
  }
  if (end < text.length) parts.push({ type: "text", text: text.slice(end) });
  return parts;
}
