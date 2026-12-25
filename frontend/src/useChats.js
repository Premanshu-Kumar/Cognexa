import { useCallback, useEffect, useRef, useState } from "react";

import { askQuestion, deleteChat, getChat, getChats } from "./api.js";
import { follow, fromSaved, toHistory, toResult } from "./exchange.js";

// The open chat is part of the address, so reload and Back work
const chatInAddress = () => /^#chat=([\w-]+)$/.exec(location.hash)?.[1] ?? null;
const addressOf = (id) => (id ? `#chat=${id}` : location.pathname);

const newId = () =>
  Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0"))
    .join("");

/**
 * The saved chats, the open one, and the actions on them. Answers go to the
 * chat they were asked in, even when another one is open by then.
 */
export function useChats() {
  const [openId, setOpenId] = useState(chatInAddress); // null is a new chat
  const [list, setList] = useState([]);
  const [loaded, setLoaded] = useState({}); // chat ID to exchanges
  const [failure, setFailure] = useState(null); // {id, message} of a chat that didn't open
  const current = useRef(openId);
  current.current = openId;

  const exchanges = openId ? loaded[openId] : [];
  const isLoaded = Boolean(exchanges);
  const busy = Boolean(exchanges?.some((exchange) => exchange.status === "waiting"));

  // The list is a convenience: if it can't be loaded, the page still works
  const loadList = useCallback(() => getChats().then(setList, () => {}), []);

  useEffect(() => {
    loadList();
    const follow = () => setOpenId(chatInAddress());
    addEventListener("popstate", follow);
    return () => removeEventListener("popstate", follow);
  }, [loadList]);

  const load = useCallback(async (id) => {
    setFailure(null);
    try {
      const saved = await getChat(id);
      setLoaded((all) => ({ ...all, [id]: all[id] || saved.exchanges.map(fromSaved) }));
    } catch (problem) {
      setFailure({ id, message: problem.message });
      loadList(); // it may have been deleted in another tab
    }
  }, [loadList]);

  useEffect(() => {
    if (openId && !isLoaded) load(openId);
  }, [openId, isLoaded, load]);

  function open(id) {
    if (id === openId) return;
    history.pushState(null, "", addressOf(id));
    setOpenId(id);
    // Its answers have been seen: don't announce or animate them again
    setLoaded((all) =>
      all[id] ? { ...all, [id]: all[id].map((e) => ({ ...e, fresh: false })) } : all,
    );
  }

  async function ask(question, replacing) {
    question = question.trim();
    if (!question || busy || !isLoaded) return;
    const chatId = openId || newId();
    const id = newId();
    const earlier = exchanges.filter((exchange) => exchange.id !== replacing);
    setLoaded((all) => ({
      ...all,
      [chatId]: [...earlier, { id, question, status: "waiting", fresh: true }],
    }));
    setOpenId(chatId);
    const update = (change) =>
      setLoaded((all) => ({
        ...all,
        [chatId]: all[chatId].map((exchange) =>
          exchange.id === id ? { ...exchange, ...change(exchange) } : exchange,
        ),
      }));

    let result;
    try {
      const response = await askQuestion(question, chatId, toHistory(earlier), (events) =>
        update((exchange) => ({ draft: follow(exchange.draft, events) })),
      );
      result = { ...toResult(response), unsaved: !response.saved };
    } catch (problem) {
      result = { status: "failed", error: problem.message };
    }
    update(() => ({ ...result, draft: undefined }));
    if (result.unsaved === false) {
      // Only a saved chat gets an address, because only that can be opened again
      if (current.current === chatId) history.replaceState(null, "", addressOf(chatId));
      setList((all) => [
        all.find((chat) => chat.id === chatId) || { id: chatId, title: question },
        ...all.filter((chat) => chat.id !== chatId),
      ]);
    }
  }

  async function remove(id) {
    await deleteChat(id);
    setList((all) => all.filter((chat) => chat.id !== id));
    if (current.current === id) {
      history.replaceState(null, "", addressOf(null));
      setOpenId(null);
    }
    setLoaded(({ [id]: _, ...others }) => others);
  }

  return {
    list,
    openId,
    exchanges: exchanges || [],
    isLoaded,
    busy,
    failure: failure?.id === openId && !isLoaded ? failure.message : "",
    ask,
    open,
    remove,
    retry: () => load(openId),
  };
}
