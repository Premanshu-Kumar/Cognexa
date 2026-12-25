import assert from "node:assert/strict";
import { test } from "node:test";

import { closestPages, findEvidence, pageLabel, splitSentences } from "./evidence.js";
import { follow, fromSaved, readable, toHistory, toResult } from "./exchange.js";
import { describeLimit, isLow } from "./limits.js";
import { parseBlocks, parseInline } from "./markdown.js";
import { describeSteps } from "./steps.js";
import { describeCheck, describeFailure } from "./verification.js";
import { askQuestion, deleteChat, getChats, logIn, whenLoggedOut } from "./api.js";
import { inline } from "../one-file.js";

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

const scored = (page, similarity, keyword_score, rerank_score) => ({
  ...chunk(LEAVE, page), similarity, keyword_score, rerank_score,
});
const PASSED = { status: "passed", checks: ["figures", "llm"] };

test("the steps say what was judged, done and checked", () => {
  const texts = (jev, results = [scored(3, 0.7, 0.6, 6), scored(1, 0.4, 0, -6)], provider = "groq") =>
    describeSteps({ provider, jev, results }).steps.map((step) => step.text);
  const rag = { intent: "rag_query", intent_method: "heuristic", tool_used: "rag_query" };

  assert.deepEqual(texts({ ...rag, verification: PASSED }), [
    "Treated this as a question about your documents.",
    "Searched your documents and wrote the answer from the 2 best passages.",
    "Compared every statement with those passages and found nothing unsupported.",
  ]);
  const missing = { status: "skipped", reason: "no answer given" };
  assert.match(texts({ ...rag, verification: missing })[1], /the answer isn't there/);
  assert.match(texts({ ...rag, verification: { status: "rejected" } })[2], /no answer is shown/);
  assert.match(texts({ ...rag, verification: PASSED }, [scored(3, 0.7, 0.6, 6)])[1], /the best passage\./);
  assert.match(texts({ ...rag, verification: missing }, [])[1], /found no passages/);
  assert.match(texts({ ...rag, verification: missing }, undefined, "stub")[1], /no answer was written/);

  const hello = texts({
    intent: "greeting", intent_method: "llm", tool_used: "greeting",
    verification: { status: "skipped", reason: "no sources used" },
  }, []);
  assert.match(texts({ intent: "compare", tool_used: "compare" })[0], /reads like a request to compare/);
  assert.deepEqual(hello, [
    "The AI read this as small talk.",
    "Sent a standard reply, without a search or the AI.",
    "There was no answer from your documents to check.",
  ]);
});

test("search scores are shown out of 100, in the order of the search", () => {
  const results = [scored(3, 0.6767, 0.5912, 6.0755), scored(1, -0.02, 0, -6.1513)];
  const { steps, scores } = describeSteps({ jev: null, results });
  assert.deepEqual(steps, []); // JEV is switched off
  assert.deepEqual(scores.columns, ["Meaning", "Words", "Rating"]);
  assert.deepEqual(scores.rows, [
    { label: "leave.pdf, page\u00a03", values: [68, 59, 100] },
    { label: "leave.pdf, page\u00a01", values: [0, 0, 0] },
  ]);
  const unrated = describeSteps({ jev: null, results: [scored(3, 0.7, 0.6)] }).scores;
  assert.deepEqual(unrated.rows[0].values, [70, 60]);
  assert.doesNotMatch(unrated.note, /second model/);
});

test("time and tokens are shown, and older chats show no empty section", () => {
  const jev = { intent: "rag_query", tool_used: "rag_query", orchestration_time_ms: 1812.4 };
  const cost = (more) => describeSteps({ provider: "groq", jev, results: [], ...more }).cost;
  assert.equal(cost({ model: "m", tokens_used: 2231 }), "Took 1.8 seconds and 2,231 tokens with m.");
  assert.equal(cost({ provider: "stub", model: "stub" }), "Took 1.8 seconds.");
  assert.equal(cost({ jev: { ...jev, orchestration_time_ms: 0.2 } }), "Took less than 0.1 seconds.");
  assert.equal(describeSteps({ jev: { verification: PASSED }, results: [chunk(LEAVE, 3)] }), null);
});

test("service failures are explained without showing the raw error", () => {
  assert.match(describeFailure("Error code: 429 - org_123"), /reached its limit/);
  assert.match(describeFailure("Error code: 401 - Invalid API Key"), /didn't accept the key/);
  assert.doesNotMatch(describeFailure("Error code: 500 - org_123"), /org_123/);
});

test("a saved answer shows the same as a new one", () => {
  const response = {
    answer: "Partners receive 4 weeks of fully paid paternity leave.",
    provider: "groq",
    jev: { verification: { status: "passed", checks: ["figures", "llm"], problems: [] } },
    results: [chunk(LEAVE, 3)],
  };
  const { id, question, ...shown } = fromSaved({ id: 7, question: "Paternity?", response });
  assert.equal(id, "7");
  assert.equal(question, "Paternity?");
  assert.deepEqual(shown, toResult(response));
  assert.equal(shown.check.label, "Verified");
  assert.equal(shown.evidence.matching[0].page, 3);
});

test("follow-ups send the last four answered questions", () => {
  const done = (n) => ({ question: `q${n}`, answer: `a${n}`, status: "done" });
  const history = toHistory([
    done(1), done(2), done(3), { question: "x", status: "failed" }, done(4), done(5),
  ]);
  assert.equal(history.length, 8);
  assert.deepEqual(history[0], { role: "user", content: "q2" });
  assert.deepEqual(history[7], { role: "assistant", content: "a5" });
});

test("a lost connection is retried when reading, never when asking or deleting", async (t) => {
  let sent = [];
  let lost = [];
  t.mock.method(globalThis, "fetch", async (path, options) => {
    sent.push(`${options?.method || "GET"} ${path.replace("/api/", "")}`);
    if (lost.includes(sent.length)) throw new TypeError("Failed to fetch");
    return new Response(JSON.stringify({ conversations: ["a chat"] }));
  });
  const attempt = async (losses, action) => {
    [sent, lost] = [[], losses];
    const problem = await action().then(() => "fine", ({ message }) => message.slice(0, 11));
    return [problem, ...sent];
  };
  const chats = "GET conversations";
  assert.deepEqual(await attempt([1, 2], getChats), ["fine", chats, chats, chats]);
  assert.deepEqual(await attempt([1, 2, 3], getChats), ["Can't reach", chats, chats, chats]);

  // A harmless request finds a connection that works
  const [health, remove] = ["GET health", "DELETE conversations/c1"];
  const ask = () => askQuestion("Q?", "c1", []);
  assert.deepEqual(await attempt([1], () => deleteChat("c1")), ["fine", health, health, remove]);
  assert.deepEqual(await attempt([2], () => deleteChat("c1")), ["Can't reach", health, remove]);
  assert.deepEqual(await attempt([2], ask), ["Can't reach", health, "POST chat"]);
  assert.deepEqual(await attempt([1, 2, 3], ask), ["Can't reach", health, health, health]);
});

test("the page notices when nobody is logged in any more", async (t) => {
  let status = 401;
  t.mock.method(globalThis, "fetch", async () => new Response('{"error": "No."}', { status }));
  let noticed = 0;
  const stop = whenLoggedOut(() => noticed++);
  await assert.rejects(getChats(), { message: "No." });
  assert.equal(noticed, 1);
  status = 403; // such as a wrong password
  await assert.rejects(logIn("Asha", "wrong"), { message: "No." });
  assert.equal(noticed, 1);
  stop();
  status = 401;
  await assert.rejects(getChats());
  assert.equal(noticed, 1);
});

test("the built page carries its own script and styles", () => {
  const html =
    '<head><script type="module" crossorigin src="/assets/a.js"></script>' +
    '<link rel="icon" href="data:image/svg+xml,x"><link rel="stylesheet" href="/assets/a.css"></head>';
  const { page, placed } = inline(html, {
    "assets/a.js": 'show("$& </script>")',
    "assets/a.css": "p{color:red}",
  });
  assert.equal(
    page,
    '<head><script type="module">show("$& \\x3C/script>")</script>' +
      '<link rel="icon" href="data:image/svg+xml,x"><style>p{color:red}</style></head>',
  );
  assert.deepEqual(placed, ["assets/a.js", "assets/a.css"]);
  assert.deepEqual(inline(html, {}), { page: html, placed: [] });
});

test("an answer is followed while it is written", async (t) => {
  const lines = [
    { type: "status", status: "writing" },
    { type: "text", text: "You get “99” " },
    { type: "text", text: "days" },
    { type: "status", status: "checking" },
    { type: "status", status: "rewriting" },
    { type: "text", text: "22 days" },
    { type: "done", response: { answer: "22 days" } },
  ].map((event) => `${JSON.stringify(event)}\n`).join("");
  const reply = (bytes) =>
    t.mock.method(globalThis, "fetch", async () => new Response(new ReadableStream({
      start(controller) {
        // Every byte on its own: lines and letters arrive in halves
        for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
        controller.close();
      },
    })));
  const bytes = new TextEncoder().encode(lines);

  reply(bytes);
  let draft;
  const seen = [];
  const response = await askQuestion("Q?", "c1", [], (events) => {
    draft = follow(draft, events);
    seen.push(`${draft.stage}: ${draft.text}`);
  });
  assert.deepEqual(response, { answer: "22 days" });
  assert.deepEqual(seen, [
    "writing: ", "writing: You get “99” ", "writing: You get “99” days",
    "checking: You get “99” days", "rewriting: ", "rewriting: 22 days",
    "rewriting: 22 days", // the last line changes nothing
  ]);

  reply(bytes.slice(0, 100));
  await assert.rejects(askQuestion("Q?", "c1", [], () => {}), /connection to Cognexa was lost/);
  reply(new TextEncoder().encode('{"type": "error", "error": "Chat failed"}\n'));
  await assert.rejects(askQuestion("Q?", "c1", [], () => {}), /had a problem/);
});

test("a response is read to its end", async (t) => {
  let ended = false;
  const parts = ['{"type": "done", "response": ', '{"answer": "22 days"}}\n'];
  const body = new ReadableStream({
    pull(controller) {
      if (parts.length) return controller.enqueue(new TextEncoder().encode(parts.shift()));
      ended = true;
      controller.close();
    },
  }, { highWaterMark: 0 });
  t.mock.method(globalThis, "fetch", async (path) => new Response(path.endsWith("/chat") ? body : "{}"));
  assert.deepEqual(await askQuestion("Q?", "c1", [], () => {}), { answer: "22 days" });
  assert.ok(ended);
});

test("a draft that stops inside a bold phrase is still readable", () => {
  assert.equal(readable("You get **22 da"), "You get **22 da**");
  assert.equal(readable("You get **22 days*"), "You get **22 days**");
  assert.equal(readable("You get **22 days** a year"), "You get **22 days** a year");
  assert.equal(readable("You get **"), "You get");
  assert.equal(readable("**Leave**\n22 days"), "**Leave**\n22 days");
});

test("people see how many questions they have left", () => {
  const limit = (left, of, shared = false, message = null) => ({ left, of, shared, message });
  assert.equal(describeLimit(limit(7, 10)), "7 of 10 questions left.");
  assert.equal(describeLimit(limit(1, 30, true)), "1 question left for everyone together.");
  assert.equal(describeLimit(limit(0, 10, false, "Ask again in 5 minutes.")), "Ask again in 5 minutes.");
  assert.equal(describeLimit(null), ""); // the admin
  assert.deepEqual([limit(4, 10), limit(3, 10), limit(0, 0), null].map(isLow), [false, true, true, false]);
});
