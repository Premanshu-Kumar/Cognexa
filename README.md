# Cognexa

**Ask questions about your own documents, and see the exact sentence each answer comes from.**

Cognexa is a full-stack AI chatbot for PDF, Word and text files. It finds the right pages,
lets an AI model write the answer from them, and checks that answer against the pages before
marking it as verified.

[![Tests](https://github.com/Premanshu-Kumar/Cognexa/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Premanshu-Kumar/Cognexa/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![React 19](https://img.shields.io/badge/React-19-61DAFB)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/chat-page-dark.png">
  <img src="docs/chat-page.png" alt="The chat page: an answer marked as verified, the steps and search scores behind it, and beside it the highlighted sentence from page 3 of the leave policy">
</picture>

*Sample documents of a made-up company. The answer is a real one, saved from the
[20-question test](evaluation/results/sample.md) and replayed for this picture.*

[Features](#features) · [Results](#results) · [How it works](#how-it-works) ·
[Try it](#try-it) · [Technology](#technology) · [Status](#status)

## Features

- **Answers with proof:** the supporting sentence is highlighted beside the answer, with its
  document and page.
- **Checked answers:** an answer the documents don't support is rewritten once. If that fails
  too, Cognexa says so instead of showing it.
- **Search by meaning and by words:** it finds everyday wording as well as exact codes and
  names. A second model then puts the best passages first.
- **Nothing hidden:** "How this was answered" shows each step, the search scores and the time.
- **A complete chat page:** answers appear while they are written, chats are saved, and it
  works on phones, by keyboard, and in light or dark mode.
- **Ready for several people:** accounts, private chats, and limits on questions and sign-ups.

## Results

Measured with 153 questions about 24 pages of sample HR policies. The search figures below
are from 30 questions that were never used for tuning.

| What was tested | Result |
|---|---|
| Correct page in the top 5 | **93%** |
| Correct page ranked first | **80%** (70% with search by meaning only) |
| Answers by a real AI model, checked by hand | **19 of 20** right |
| Hand-written answers judged correctly by the Verify step | **48 of 48** |

The last two are small tests, so expect more mistakes in real use. A test of the AI's answers
to all 153 questions is under way. [How it was measured, and where it is weak](docs/evaluation.md)

## How it works

Every question goes through three steps, called JEV (Judge, Execute, Verify):

1. **Judge** decides what is being asked: a question, a summary, a comparison or small talk.
2. **Execute** runs the right tool for it. The tool searches the documents, picks the best
   passages and has the AI model write an answer from them.
3. **Verify** compares every statement and figure in the answer with those passages.

```text
              React chat page
                     │
                 Flask API
                     │
       ┌─────────────┴─────────────┐
       │  Judge → Execute → Verify │
       └─────────────┬─────────────┘
                     │
       ┌─────────────┼─────────────┐
    Question      Summary      Comparison
       └─────────────┼─────────────┘
                     │
       ┌─────────────┼─────────────┐
     Search       Reranking     AI model
  (ChromaDB and  (local model)  (Groq or
    keywords)                    OpenAI)
```

## Try it

You need [Docker](https://docs.docker.com/get-started/get-docker/). An AI key from
[Groq](https://console.groq.com/keys) (free tier available) or OpenAI is optional: without
one, Cognexa shows the closest pages but writes no answers.

```bash
git clone https://github.com/Premanshu-Kumar/Cognexa.git
cd Cognexa
cp .env.example .env              # Windows: copy .env.example .env
```

Put your key into `.env`, then start Cognexa and open <http://localhost:5000>:

```bash
docker compose up -d
```

The first time, this downloads about 760 MB. Your files are stored on your computer, but your
questions, recent messages and the matching parts of your documents are sent to the AI
provider. To try it out, add the sample policies from
[`evaluation/corpus`](evaluation/corpus).

More: [running it without Docker, showing it to others, putting it online, accounts and
limits](docs/setup.md) · [API endpoints](docs/api.md)

## Technology

| Part | Built with |
|---|---|
| Backend | Python, Flask, Waitress, SQLite |
| Search | ChromaDB, Sentence Transformers, keyword search, a reranking model |
| AI models | Groq or OpenAI |
| Chat page | React, Vite, CSS |
| Testing and delivery | pytest, Node's test runner, GitHub Actions, Docker |

```text
├── backend/
│   ├── agents/        # Judge, Execute, Verify, and the tools
│   ├── api/           # REST endpoints
│   ├── config/        # Settings, read from .env
│   └── rag/           # Reading files, search, reranking, writing answers
├── frontend/src/      # Chat page
├── evaluation/        # Test questions, sample policies, results
├── tests/             # Backend and Docker tests
└── docs/              # Setup, API and evaluation in detail
```

## Status

| Phase | Status | Still open |
|---|---|---|
| 1. Foundation | Done | |
| 2. Search and answers | Done | |
| 3. Judge, Execute, Verify | Nearly done | Test of AI answers to all 153 questions |
| 4. Advanced search | Started | Query rewriting by AI, searching in several steps, shorter context |
| 5. Chat page | Done | |
| 6. Evaluation | Started | Larger tests of answer quality and speed |
| 7. Production | Started | Monitoring, error tracking, automatic deployment |

## License and author

[Apache License 2.0](LICENSE). Built by **Premanshu Kumar**
([@Premanshu-Kumar](https://github.com/Premanshu-Kumar)), B.Tech Computer Science Engineering,
specialising in Data Science. [Contributors and AI assistance](CONTRIBUTORS.md)
