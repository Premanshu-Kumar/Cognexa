import { memo } from "react";

import { parseBlocks, parseInline } from "./markdown.js";

function Inline({ text, parts = parseInline(text) }) {
  return parts.map((part, i) => {
    switch (part.type) {
      case "strong":
        return <strong key={i}><Inline parts={part.parts} /></strong>;
      case "em":
        return <em key={i}><Inline parts={part.parts} /></em>;
      case "code":
        return <code key={i}>{part.text}</code>;
      case "break":
        return <br key={i} />;
      default:
        return part.text;
    }
  });
}

function List({ list }) {
  const Tag = list.ordered ? "ol" : "ul";
  return (
    <Tag start={list.ordered ? list.start : undefined}>
      {list.items.map((item, i) => (
        <li key={i}>
          <Inline text={item.text} />
          {item.children && <List list={item.children} />}
        </li>
      ))}
    </Tag>
  );
}

function Table({ header, rows }) {
  return (
    <div className="table-scroll" tabIndex={0} role="region" aria-label="Table">
      <table>
        <thead>
          <tr>{header.map((cell, i) => <th key={i} scope="col"><Inline text={cell} /></th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>{row.map((cell, j) => <td key={j}><Inline text={cell} /></td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// Kept while other answers are being written
export default memo(function Markdown({ text }) {
  return parseBlocks(text).map((block, i) => {
    switch (block.type) {
      case "heading":
        return <h3 key={i}><Inline text={block.text} /></h3>;
      case "list":
        return <List key={i} list={block} />;
      case "table":
        return <Table key={i} {...block} />;
      case "code":
        return <pre key={i}>{block.text}</pre>;
      default:
        return <p key={i}><Inline text={block.text} /></p>;
    }
  });
});
