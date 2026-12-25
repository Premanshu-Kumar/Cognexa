import assert from "node:assert/strict";
import { test } from "node:test";

import { closestPages, findEvidence, pageLabel, splitSentences } from "./evidence.js";
import { parseBlocks, parseInline } from "./markdown.js";
import { describeCheck, describeFailure } from "./verification.js";

const chunk = (text, page, source = "leave.pdf") => ({
  text,
  metadata: { source, page, document_id: source },
});
const LEAVE =
  "Birth mothers receive 26 weeks of maternity leave.\n\nPartners receive 4 weeks of fully\npaid paternity leave. It must be taken within 6 months of the birth.\n\nBereavement leave is 5 days.";

test("the sentence behind the answer is marked, with context around it", () => {
  const { matching, searched } = findEvidence("New fathers get **4 weeks** of paid paternity leave.", [
    chunk("Salaries are paid on the last working day.", 1, "pay.pdf"),
    chunk(LEAVE, 3),
  ]);
  assert.equal(matching.length, 1);
  assert.equal(pageLabel(matching[0]), "leave.pdf, page 3");
  assert.deepEqual(
    matching[0].parts.filter((p) => p.marked).map((p) => p.text),
    ["Partners receive 4 weeks of fully paid paternity leave."],
  );
  assert.equal(matching[0].parts.length, 3);
  assert.deepEqual(searched.map(pageLabel), ["pay.pdf, page 1"]);
});

test("neighbouring marks are joined", () => {
  const { matching } = findEvidence(
    "Partners receive 4 weeks of fully paid paternity leave, taken within 6 months of the birth.",
    [chunk(LEAVE, 3)],
  );
  assert.deepEqual(matching[0].parts.map((p) => p.marked), [false, true, false]);
});

test("a comparison marks both sides, but not the page title", () => {
  const { matching } = findEvidence(
    "## Parental leave policy\n| Maternity | Paternity |\n|---|---|\n| 26 weeks fully paid for the first two children, up to 8 weeks before the expected delivery date | 4 weeks fully paid, for partners |",
    [
      chunk(
        "Leave Policy - Parental Leave\nBirth mothers receive 26 weeks of fully paid maternity leave for the first two children, of which up to 8 weeks may be taken before the expected delivery date.\n\nEmployees who adopt a child receive 16 weeks of adoption leave.\n\nPartners receive 4 weeks of fully paid paternity leave.",
        3,
      ),
    ],
  );
  const { parts } = matching[0];
  assert.deepEqual(parts.map((p) => p.marked), [false, true, false, true]);
  assert.equal(parts[0].text, "Leave Policy - Parental Leave\n");
});

test("nothing is marked when the answer matches no page", () => {
  const { matching, searched } = findEvidence("I don't have enough information.", [chunk(LEAVE, 3)]);
  assert.equal(matching.length, 0);
  assert.equal(searched.length, 1);
});

test("without an answer, the best search results are shown unmarked", () => {
  const { matching, searched } = closestPages([
    chunk("Title\nFirst.", 2), chunk("Again.", 2), chunk("Second.", 1), chunk("Third.", 3),
  ]);
  assert.deepEqual(matching.map((p) => p.page), [2, 1]);
  assert.deepEqual(matching[0].parts, [{ text: "Title\n First.", marked: false }]);
  assert.deepEqual(searched.map((p) => p.page), [3]);
});

test("chunks of one page are shown once", () => {
  const { matching } = findEvidence("Partners get 4 weeks of paid paternity leave", [
    chunk(LEAVE, 3),
    chunk("Partners receive 4 weeks of fully paid paternity leave.", 3),
  ]);
  assert.equal(matching.length, 1);
});

test("amounts match in either number format, and files without pages work", () => {
  const { matching } = findEvidence("The sum insured is ₹600,000 per family.", [
    chunk("The sum insured is INR 6,00,000 per family per year.", undefined, "pay.txt"),
  ]);
  assert.equal(pageLabel(matching[0]), "pay.txt");
});

test("sentences survive line breaks and decimals", () => {
  assert.deepEqual(splitSentences("It is 3.5 days\nper year. Ask HR."), ["It is 3.5 days per year.", "Ask HR."]);
});

test("markdown blocks", () => {
  const blocks = parseBlocks(
    "## Leave\nTwo options:\n\n1. **Annual** leave\n   - ask first\n\n2. Unpaid leave\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n---\nDone.",
  );
  assert.deepEqual(blocks.map((b) => b.type), ["heading", "paragraph", "list", "table", "paragraph"]);
  const list = blocks[2];
  assert.equal(list.ordered, true);
  assert.equal(list.items.length, 2);
  assert.equal(list.items[0].children.items[0].text, "ask first");
  assert.deepEqual(blocks[3].rows, [["1", "2"]]);
});

test("inline markdown, and text that only looks like it", () => {
  assert.deepEqual(parseInline("a **b** `c`").map((p) => p.type), ["text", "strong", "text", "code"]);
  assert.deepEqual(parseInline("*note*").map((p) => p.type), ["em"]);
  assert.deepEqual(parseInline("2 * 3 * 4").map((p) => p.type), ["text"]);
  assert.deepEqual(parseInline("<img src=x onerror=alert(1)>"), [
    { type: "text", text: "<img src=x onerror=alert(1)>" },
  ]);
});

test("the badge claims only what was checked", () => {
  const label = (verification, provider = "groq") =>
    describeCheck({ provider, jev: { verification } })?.label;
  assert.equal(label({ status: "passed", checks: ["figures", "llm"] }), "Verified");
  assert.equal(label({ status: "passed", checks: ["figures"] }), "Figures verified");
  assert.equal(label({ status: "corrected", checks: ["figures", "llm"] }), "Verified after a rewrite");
  assert.equal(label({ status: "rejected" }), "Couldn't be verified");
  assert.equal(label({ status: "skipped", reason: "no answer given" }), "Not in your documents");
  assert.equal(label({ status: "skipped", reason: "no sources used" }), undefined);
  assert.equal(label({ status: "skipped", reason: "stub mode" }, "stub"), "No AI key set");
  assert.equal(describeCheck({ provider: "groq", jev: null }), null);
});

test("service failures are explained without showing the raw error", () => {
  assert.match(describeFailure("Error code: 429 - org_123"), /reached its limit/);
  assert.match(describeFailure("Error code: 401 - Invalid API Key"), /didn't accept the key/);
  assert.doesNotMatch(describeFailure("Error code: 500 - org_123"), /org_123/);
});
