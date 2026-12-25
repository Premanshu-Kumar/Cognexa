# API endpoints

[Back to the README](../README.md)

Everything needs a login, except the health check, signing up and logging in.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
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
