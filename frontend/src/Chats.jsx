import { useState } from "react";

import DeletableRow from "./DeletableRow.jsx";

const SHORT = 5;

export default function Chats({ chats, openId, busy, onOpen, onDelete }) {
  const [all, setAll] = useState(false);
  if (!chats.length) return null;
  const hidden = chats.length - SHORT;
  // The open chat always shows, because that is where it can be deleted
  const shown = all ? chats : chats.filter((chat, i) => i < SHORT || chat.id === openId);

  return (
    <section className="chats" aria-labelledby="chats-title">
      <h2 id="chats-title">Chats</h2>
      <ul className="rows">
        {shown.map((chat) => {
          const isOpen = chat.id === openId;
          return (
            <DeletableRow key={chat.id} name={`the chat “${chat.title}”`}
              warning="Delete this chat? This can't be undone."
              canDelete={isOpen && !busy} onDelete={() => onDelete(chat.id)}>
              <button type="button" className="chat-title" title={chat.title}
                aria-current={isOpen || undefined} onClick={() => onOpen(chat.id)}>
                {chat.title}
              </button>
            </DeletableRow>
          );
        })}
      </ul>
      {hidden > 0 && (
        <button type="button" className="quiet more" onClick={() => setAll(!all)}>
          {all ? "Show fewer" : `Show all ${chats.length} chats`}
        </button>
      )}
    </section>
  );
}
