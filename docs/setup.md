# Setting up Cognexa

[Back to the README](../README.md)

- [Download and AI key](#download-and-ai-key)
- [With Docker](#with-docker)
- [Show it to others for a while](#show-it-to-others-for-a-while)
- [Put it online](#put-it-online)
- [Without Docker](#without-docker)
- [Accounts](#accounts)
- [Limits](#limits)
- [Saved chats](#saved-chats)
- [Development](#development)

## Download and AI key

```bash
git clone https://github.com/Premanshu-Kumar/Cognexa.git
cd Cognexa
cp .env.example .env              # Windows: copy .env.example .env
```

Open `.env` and set either `GROQ_API_KEY` (free tier available) or `OPENAI_API_KEY`, and
leave the other one empty. With both empty, Cognexa shows the closest pages but writes no
answers.

Your questions, recent messages of the chat and the matching parts of your documents are sent to the AI provider you
choose.

## With Docker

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

## Show it to others for a while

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

## Put it online

[`fly.toml`](../fly.toml) has the settings for [Fly.io](https://fly.io). Its free plan includes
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

## Without Docker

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

## Accounts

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

## Limits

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

## Saved chats

Chats, including the passages they quote, are saved on the computer that runs Cognexa. On
the page, only their owner can open them, but they aren't encrypted: whoever has access to
that computer can read them. Deleting a document doesn't remove its quotes from saved chats;
delete those chats too.

## Development

To work on the page, keep `python backend/app.py` running and use `npm run dev` in
`frontend/`. To run the tests:

```bash
pytest                            # backend
cd frontend && npm test           # chat page
python tests/docker_check.py      # the Docker version, with its own port and data
```

GitHub also runs them for every pull request and every change to `main`.
