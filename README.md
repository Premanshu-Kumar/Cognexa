# 🤖 Domain-Specific Q&A Chatbot — RAG + JEV

> An intelligent, domain-specific AI knowledge assistant that combines **Retrieval-Augmented Generation (RAG)** with **JEV-based orchestration** to provide grounded, context-aware answers from private document collections.

[![Tests](https://github.com/Premanshu-Kumar/Cognexa/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Premanshu-Kumar/Cognexa/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![React](https://img.shields.io/badge/React-19-61DAFB)
![Flask](https://img.shields.io/badge/Flask-Backend-black)
![RAG](https://img.shields.io/badge/AI-RAG-purple)
![JEV](https://img.shields.io/badge/AI-JEV-orange)
![Status](https://img.shields.io/badge/Phase%205-Completed-brightgreen)
![License](https://img.shields.io/badge/License-Apache%202.0-blue)

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Why This Project](#-why-this-project)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [RAG Pipeline](#-rag-pipeline)
- [JEV Integration](#-jev-integration)
- [Project Roadmap](#-project-roadmap)
- [Project Structure](#-project-structure)
- [Technology Stack](#-technology-stack)
- [Current Status](#-current-status)
- [Getting Started](#-getting-started)
- [API Endpoints](#api-endpoints)
- [Evaluation](#-evaluation)
- [Future Enhancements](#-future-enhancements)
- [Resume Description](#-resume-description)
- [License](#-license)

---

# 🚀 Overview

![The chat page: saved chats and documents on the left, an answer with its Verified badge, the steps and search scores behind it, and the sentence it rests on highlighted beside it](docs/chat-page.png)

The **Domain-Specific Q&A Chatbot** is a full-stack AI application designed to answer questions from a user's private knowledge base.

Instead of relying only on an LLM's pre-trained knowledge, the system retrieves relevant information from uploaded documents and uses that information to generate **grounded responses with source references**.

The project is being evolved from a traditional RAG chatbot into an **Agentic RAG system using JEV orchestration**.

### Current Evolution

```text
Traditional RAG
      ↓
Reliable RAG
      ↓
JEV Orchestration
      ↓
Agentic RAG
      ↓
Evaluation
      ↓
Production AI Knowledge Assistant
```

---

# 🎯 Why This Project?

General-purpose AI models can sometimes:

- Generate unsupported information
- Lack access to private documents
- Fail to retrieve domain-specific information
- Provide answers without verifiable sources

This project addresses these problems by combining:

### 🔹 Retrieval-Augmented Generation

Retrieve relevant document chunks before generating an answer.

### 🔹 Grounded Generation

The LLM generates answers using retrieved context instead of relying purely on internal knowledge.

### 🔹 Source Attribution

Relevant document sources are returned alongside answers.

### 🔹 JEV Orchestration

JEV (Judge → Execute → Verify) decides **how each question should be handled**, and checks the answer against your documents. Until it passes, the page marks it as a draft.

---

# ✨ Key Features

## ✅ Currently Implemented

### 🖥️ Chat Page

- The document's own sentence is highlighted beside each answer
- Answers appear while they are written, marked as a draft until they are checked
- "Verified" badge that says what was checked and what was found
- "How this was answered" shows the Judge, Execute and Verify steps, the search scores of each passage, and the time and tokens used
- Chats are saved, so you can reopen them after closing the page or restarting Cognexa
- Add documents by button or drag and drop, and delete them
- Works on phones, by keyboard, and in light or dark mode

### 🔐 Accounts

- Nothing but the login page works without an account
- Chats are private to each person; documents are shared by everyone
- The first account is the admin, who can delete other accounts with their chats
- Passwords are stored as scrypt hashes, and guessing them is slowed down
- Sign-up can be switched off
- Limits on questions and new accounts, so that visitors can't use up all AI requests

### 📄 Document Knowledge Base

- Upload PDF, Word and text documents
- Extract document text
- Split documents into chunks
- Generate embeddings
- Store embeddings in ChromaDB
- Maintain document metadata

### 🔎 Semantic Retrieval

- Convert user questions into embeddings
- Perform similarity search
- Retrieve Top-K relevant chunks
- Apply similarity score filtering

### 🧠 Grounded RAG

- Retrieved chunks are passed to the LLM
- Context-aware prompt construction
- Anti-hallucination instructions
- Grounded responses

### 💬 Conversational Chat

- `/api/chat` endpoint
- Conversation history support
- Context-aware responses
- Source citations
- Input validation
- Error handling

### 🔌 Multiple LLM Providers

The current implementation supports automatic provider selection between configured providers such as:

- OpenAI
- Groq

A stub/fallback mode is also available when an API key is not configured.

---

# 🏗️ System Architecture

```text
              React chat page
                     │
                     ▼
                 Flask API
                     │
                     ▼
        ┌─────────────────────────┐
        │    JEV Orchestrator     │
        │                         │
        │  Judge    what is asked │
        │  Execute  the right tool│
        │  Verify   the answer    │
        └────────────┬────────────┘
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
     RAG tool     Summary     Comparison
        │            │            │
        └────────────┼────────────┘
                     ▼
               RAG pipeline
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
     Search      Reranking       LLM
 (ChromaDB and   (local model)  (Groq or
   keywords)                     OpenAI)
```

If an answer isn't supported by the documents, JEV has it written again once. If that
fails too, it says so instead of showing the answer.

---

# 🔍 RAG Pipeline

The current RAG pipeline follows:

```text
User Question
      │
      ▼
Question Embedding
      │
      ▼
Vector Similarity Search
      │
      ▼
Top-K Relevant Chunks
      │
      ▼
Similarity Filtering
      │
      ▼
Context Construction
      │
      ▼
Grounded Prompt
      │
      ▼
LLM Generation
      │
      ▼
Answer + Sources
```

The existing RAG implementation remains the foundation of the project.

---

# 🤖 JEV Integration

## Why JEV?

JEV is an **orchestration layer** on top of the existing RAG system.

The goal is not to replace RAG.

Instead:

```text
                JEV
                 │
       ┌─────────┼─────────┐
       ▼         ▼         ▼
      RAG     Summary   Comparison
      Tool     Tool       Tool
       │
       ▼
 Existing RAG Pipeline
```

This allows the system to evolve from:

> "Always perform RAG"

into:

> "Understand the user's request and select the appropriate workflow."

---

# 🛣️ Project Roadmap

## Phase 1 — Project Foundation ✅

**Status: Completed**

- Project structure
- Flask backend
- React frontend foundation
- Environment configuration
- Document ingestion foundation
- Basic API structure
- Vector database setup
- Initial RAG components

### Upgraded

- Page-level citations for PDFs
- Word tables, and UTF-8 / UTF-16 / Windows-1252 text files
- Duplicate detection by content, and replacement of changed files
- List and delete documents
- File content checks, clear errors for unreadable files
- Safe server defaults: local-only, debug off, no access for other websites

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Health check, the only one here that needs no login |
| GET, POST | `/api/account` | See who is logged in and how many questions they have left, or create an account |
| PUT | `/api/account/password` | Change your password |
| POST | `/api/login`, `/api/logout` | Log in or out; the login is kept in a cookie |
| GET | `/api/people` | List accounts (admin) |
| DELETE | `/api/people/<id>` | Delete an account with its chats (admin) |
| POST | `/api/upload` | Upload and index a PDF, DOCX or TXT file |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents/<document_id>` | Remove a document |
| POST | `/api/search` | Semantic search |
| POST | `/api/chat` | Ask a question, with citations; `"save": true` keeps the answer, `"stream": true` sends it while it is written |
| GET | `/api/conversations` | List your saved chats |
| GET | `/api/conversations/<id>` | Open a saved chat |
| DELETE | `/api/conversations/<id>` | Delete a saved chat |

---

# Phase 2 — Core RAG Engine ✅

**Status: Completed**

### Implemented

- Query embeddings
- Cosine similarity search
- Top-K retrieval
- Similarity score filtering
- Context construction
- Anti-hallucination prompting
- LLM generation
- OpenAI/Groq provider support
- Grounded responses
- `/api/chat`
- Source citations
- Input validation
- Error handling
- Conversation history
- Stub mode without API key

---

# Phase 3 — JEV Orchestration 🚧

**Status: In progress**

This phase introduces JEV without rewriting the existing RAG implementation.

### Implemented

- JEV orchestrator (Judge → Execute → Verify)
- Intent detection and query routing
- RAG, summary and comparison tools
- Separate memory per chat session
- API integration and testing
- RAG vs JEV+RAG evaluation (search and routing)
- Verify step: checks each answer against its sources, retries once, then declines to answer

### Remaining

- Evaluation of LLM answers on all 153 questions (the test is ready; a free tier needs about four days for it)

### Target Flow

```text
/api/chat
    ↓
JEV Orchestrator
    ↓
Selected Tool
    ↓
RAG / Workflow
    ↓
Grounded Response
```

---

# Phase 4 — Advanced Agentic RAG 🚧

**Status: Started**

- Query rewriting (rule-based for follow-up questions ✅, LLM-based planned)
- Hybrid retrieval ✅
- Semantic + keyword search ✅
- Reranking ✅
- Multi-step retrieval
- Context compression
- Source verification ✅
- Agentic reasoning
- Improved memory
- Failure recovery

---

# Phase 5 — Premium Frontend ✅

**Status: Completed**

### Implemented

- Chat page with follow-up questions
- Upload, list and delete documents
- Sources beside each answer, with the matching sentence highlighted
- Verification badge
- Streaming answers: a draft that fails the check is replaced
- Saved conversations: list, reopen, continue and delete
- JEV steps and search scores for each answer
- Responsive design, light and dark theme

---

# Phase 6 — Evaluation & Analytics 🚧

**Status: Started**

Metrics ([results so far](#-evaluation)):

- Retrieval quality ✅
- Citation accuracy ✅
- JEV routing accuracy ✅
- Response latency (search ✅, full answers planned)
- Answer relevance, faithfulness and hallucination rate (20 questions checked by hand, larger test planned)
- Query success rate

---

# Phase 7 — Production & Deployment 🚧

**Status: Started**

- Docker ✅
- Production configuration
- Authentication ✅
- Database integration
- API security
- Rate limiting ✅
- Logging
- Monitoring
- Error tracking
- CI/CD (automatic tests ✅, deployment planned)
- Cloud deployment (prepared for Fly.io)

---

# 📁 Project Structure

```text
├── backend/
│   ├── agents/        # JEV: intent, routing, tools, memory, verification
│   ├── api/           # REST endpoints
│   ├── config/        # Settings, read from .env
│   ├── rag/           # Reading files, chunking, search, reranking, generation
│   ├── app.py         # Starts everything
│   ├── server.py      # Web server that keeps connections open
│   ├── accounts.py    # Accounts, passwords and logins
│   ├── limits.py      # How many questions people can ask
│   ├── database.py    # The SQLite file with accounts and chats
│   ├── conversations.py  # Saved chats
│   └── web.py         # Serves the built chat page
├── frontend/
│   └── src/           # Chat page (React)
├── evaluation/        # Test questions, sample policies, results
├── tests/             # Backend tests
├── .env.example       # Settings to copy to .env
├── Dockerfile         # Builds Cognexa and its page into one image
├── compose.yaml       # Starts that image and keeps its data
├── share.yaml         # Shows it to others at a temporary address
├── fly.toml           # Settings to put it online with Fly.io
└── requirements.txt
```

---

# 🧰 Technology Stack

### Backend
- Python
- Flask
- Waitress
- REST API

### AI / RAG
- Retrieval-Augmented Generation
- Sentence Transformers
- Embeddings
- ChromaDB
- LangChain text splitters
- OpenAI
- Groq
- JEV orchestration

### Frontend
- React
- JavaScript
- Vite
- CSS

### DevOps
- GitHub
- Docker
- GitHub Actions (automatic tests)
- Fly.io (prepared)

---

# ⚡ Getting Started

```bash
git clone https://github.com/Premanshu-Kumar/Cognexa.git
cd Cognexa
cp .env.example .env              # Windows: copy .env.example .env
```

Open `.env` and set either `GROQ_API_KEY` (free tier available) or `OPENAI_API_KEY`, and
leave the other one empty. With both empty, Cognexa shows the closest pages but writes no
answers.

Your questions and the matching parts of your documents are sent to the AI provider you
choose.

### With Docker

You only need [Docker](https://docs.docker.com/get-started/get-docker/). Run this, then open
<http://localhost:5000>:

```bash
docker compose up -d
```

The first time, this downloads about 760 MB, which can take several minutes. If port 5000 is
taken, set another `PORT` in `.env`.

`docker compose down` stops Cognexa. To update it:

```bash
git pull
docker compose up -d --build
```

Both keep your documents and chats. To delete all of them as well, stop Cognexa with
`docker compose down --volumes`.

### Show it to others for a while

This gives the Cognexa on your computer a temporary public address through a free
[Cloudflare tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/).
It needs Docker, but no Cloudflare account or card.

```bash
docker compose -f compose.yaml -f share.yaml up -d
docker compose -f compose.yaml -f share.yaml logs tunnel
```

The second command shows the address, which ends in `trycloudflare.com`. It can take a minute
to work. Open it yourself first and create an account: **the first account is the admin.**
This Cognexa has its own accounts, chats and documents, so yours can't be reached. Add only
documents that everyone may read, because anyone with the address can sign up, and visitors
use some of your AI requests.

Stop it after your demo:

```bash
docker compose -f compose.yaml -f share.yaml down
```

Its accounts and documents are kept for the next time, unless you add `--volumes`. The address
changes with each start.

### Put it online

[`fly.toml`](fly.toml) has the settings for [Fly.io](https://fly.io). Its free plan includes
$5 of usage a month once you add a card, about 170 hours awake in Singapore. Cognexa sleeps
when nobody uses it. **If you use more than $5, Fly.io bills the whole month**, about $19 if
it is awake all the time. The Billing page shows your usage.

1. Install Fly.io's tool, [flyctl](https://docs.fly.io/flyctl/install), and sign up with
   `fly auth signup`.
2. Choose a name and write it into the `app` line of `fly.toml`. Then create the app, with
   the same name:

   ```bash
   fly apps create the-name
   fly config validate --strict
   ```

3. Save your AI key. Fly.io keeps it encrypted, and it stays out of your files. Type this
   where nobody sees your screen; the key also ends up in your terminal's history:

   ```bash
   fly secrets set --stage GROQ_API_KEY=your-key
   ```

4. Put it online. One machine is enough, and a second one would have its own, empty storage:

   ```bash
   fly deploy --ha=false
   ```

5. Open `https://the-name.fly.dev` right away and create your account. **The first account is
   the admin.**

Only add documents that everyone may read: anyone can sign up. To stop that, or to change
another setting, add it under `[env]` in `fly.toml` and deploy again.

`fly deploy --ha=false` also updates Cognexa. To take it offline and **delete everything in
it**, use `fly apps destroy the-name`. Fly.io keeps daily copies of the storage for 5 days.

### Without Docker

You need Python 3.10 or newer, and Node.js 20.19+ or 22.12+ to build the chat page.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Build the page once, then start Cognexa and open <http://localhost:5000>:

```bash
cd frontend
npm install
npm run build
cd ..
python backend/app.py
```

The first start downloads two small search models. Documents and chats are saved in this
folder, separately from those of the Docker version.

If the page loads blank or doesn't open, reload it and check that `.env` says
`FLASK_DEBUG=0`. Windows sometimes refuses a browser's connection, and debug mode makes
that far more likely.

### Accounts

The page first asks you to create an account. The first account is the admin, and gets the
chats that were saved before Cognexa had a login. So create yours before others can open the
page.

After that, **anyone who can open the page can sign up, read, add and delete documents, and
use some of your AI requests.** Set `ALLOW_SIGN_UP=0` in `.env` and restart Cognexa to stop
new accounts.

If someone forgets their password, set a new one on the computer that runs Cognexa:

```bash
python -m backend.accounts "their name"
docker compose exec cognexa python -m backend.accounts "their name"     # with Docker
fly ssh console --pty -u cognexa -C "sh -c 'cd /app && python -m backend.accounts name'"  # on Fly.io
```

### Limits

These settings in `.env` keep visitors from using up your AI requests. They count the last
24 hours, and the admin has no limit. Leave one empty to switch it off.

| Setting | Default | Limits |
|---|---|---|
| `QUESTIONS_PER_PERSON` | 10 | Questions of one person |
| `QUESTIONS_TOGETHER` | 30 | Questions of everyone but the admin |
| `NEW_ACCOUNTS_PER_DAY` | 20 | New accounts |

Only answers written by the AI count, not greetings or failed answers. One question takes
about 2 to 4 AI requests. Groq's free tier allows about 100 a day, so 30 questions usually
leave some for the admin, but that isn't guaranteed.

### Saved chats

Chats, including the passages they quote, are saved on the computer that runs Cognexa. On
the page, only their owner can open them, but they aren't encrypted: whoever has access to
that computer can read them. Deleting a document doesn't remove its quotes from saved chats;
delete those chats too.

### Development

To work on the page, keep `python backend/app.py` running and use `npm run dev` in
`frontend/`. To run the tests:

```bash
pytest                            # backend
cd frontend && npm test           # chat page
python tests/docker_check.py      # the Docker version, with its own port and data
```

GitHub also runs them for every pull request and every change to `main`.

---

# 📊 Evaluation

153 labelled questions about sample HR policies (24 pages). 30 of the 137 answerable
ones are a holdout, never used for tuning.

Correct page ranked first / in top 5:

| Search | Tuning questions | Holdout questions | Median time |
|---|---:|---:|---:|
| Meaning only | 64% / 85% | 70% / 90% | 17 ms |
| + conversation-aware search | 75% / 92% | 73% / 90% | 17 ms |
| + keyword search | 74% / 90% | 80% / 87% | 20 ms |
| + both | 80% / 94% | 83% / 90% | 20 ms |
| + both and reranking (default) | 86% / 95% | 80% / 93% | 555 ms |

Times are from a 2-core CPU. The weakest area is everyday wording that shares few
words with the document (69% ranked first). Three newer embedding models were also
tested; none was clearly better, so `all-MiniLM-L6-v2` stays
([comparison](evaluation/results/models.md)).

JEV and plain RAG retrieve the same pages. JEV adds routing: it picks the correct
intent for 97% of questions and handles 88% of small talk without a search.
Real LLM answers have only been tested on a small sample: 20 questions with
`openai/gpt-oss-120b` on Groq. Checked by hand against the policies, 19 answers were right,
including all 4 where it should say it doesn't know. The other missed the page it needed.
The automatic score is lower (16 of 19) because it doesn't recognise rewordings
([all answers](evaluation/results/sample.md)).

The Verify step has two checks. The figures check is local; on 48 hand-written answers it
accepted all 24 correct ones and caught all 16 wrong figures, units and codes. It cannot
catch the other 8: claims without figures, and figures that belong to a different rule.
Those are the job of the LLM check. With it, using `openai/gpt-oss-120b` on Groq, all 48
were judged correctly. These are short, clear-cut cases, so expect some misses in real use
([figures only](evaluation/results/verify.md), [with LLM](evaluation/results/verify-llm.md)).

Full results: [`evaluation/results/report.md`](evaluation/results/report.md)

```bash
python -m evaluation.run          # offline, no API key needed
python -m evaluation.run --llm    # also scores answers, uses your API key
python -m evaluation.compare_models   # compares embedding models
python -m evaluation.sample       # asks 20 questions with a real LLM (about 45 requests)
python -m evaluation.full         # asks all 153 (about 360 requests); run it again to continue
python -m evaluation.verify       # tests the Verify step; --llm adds the LLM check
```

---

# 💼 Resume Description

> **Built an Agentic Domain-Specific Q&A Assistant using Retrieval-Augmented Generation (RAG), vector search, LLMs, and JEV-based orchestration to provide grounded, citation-backed responses from private document collections.**

---

# 🔮 Future Enhancements

- Multi-agent architecture
- Advanced hybrid retrieval
- Cross-document reasoning
- Automatic document summarization
- Knowledge graph integration
- Personalized knowledge bases
- Advanced evaluation datasets
- Voice interaction
- Multimodal document understanding
- Enterprise authentication
- Role-based access control
- Observability and monitoring

---

# 📌 Current Status

```text
Phase 1  ████████████████████  Completed
Phase 2  ████████████████████  Completed
Phase 3  ██████████████████░░  In progress
Phase 4  ████████░░░░░░░░░░░░  Started
Phase 5  ████████████████████  Completed
Phase 6  ████████░░░░░░░░░░░░  Started
Phase 7  ██████░░░░░░░░░░░░░░  Started
```

### Latest Milestone

**Phase 7 — Docker, accounts and limits ✅**

### Next Milestone

**Phase 3 — Evaluation of LLM answers on all 153 questions**

---

# 📜 License

This project is licensed under the **Apache License 2.0**.

See the [`LICENSE`](LICENSE) file for the full license text.

---

# 👨‍💻 Author

**Premanshu Kumar**

B.Tech — Computer Science Engineering  
Data Science Specialization

GitHub: `Premanshu-Kumar`

---

⭐ If you find this project useful, consider giving the repository a star!
