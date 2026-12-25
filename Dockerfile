# ── The chat page ─────────────────────────────────────────────
FROM node:24-slim AS page
WORKDIR /page
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ── Cognexa ───────────────────────────────────────────────────
FROM python:3.13-slim AS cognexa
WORKDIR /app

# The CPU build of torch is much smaller than the default one for Linux
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Not root, so that a flaw in Cognexa can't take over the whole container
RUN useradd --create-home cognexa && install -d -o cognexa /data
USER cognexa

# Part of the image, so that the first start doesn't have to download them
COPY backend/__init__.py backend/
COPY backend/config/ backend/config/
RUN python -c "from backend.config import settings; \
    from sentence_transformers import CrossEncoder, SentenceTransformer; \
    SentenceTransformer(settings.EMBEDDING_MODEL); CrossEncoder(settings.RERANK_MODEL)"

COPY backend/ backend/
COPY --from=page /page/dist frontend/dist/

# Everything that must outlive the container is in /data
ENV HOST=0.0.0.0 \
    PORT=5000 \
    UPLOAD_FOLDER=/data/uploads \
    VECTORSTORE_DIR=/data/vectorstore \
    CONVERSATIONS_DB=/data/conversations.db
VOLUME /data
EXPOSE 5000

HEALTHCHECK --start-period=2m --start-interval=2s CMD ["python", "-c", \
    "import os, urllib.request as r; r.urlopen('http://127.0.0.1:%s/api/health' % os.environ['PORT'], timeout=5)"]

# Python only stops cleanly for this signal (the same as Ctrl+C)
STOPSIGNAL SIGINT
CMD ["python", "backend/app.py"]

# ── For Fly.io ────────────────────────────────────────────────
# Its storage belongs to root. So this starts as root, only to hand /data over, and
# then runs Cognexa as its own user, like above.
FROM cognexa AS fly
USER root
ENTRYPOINT ["sh", "-c", "chown cognexa: /data && export HOME=/home/cognexa && \
    exec setpriv --reuid=cognexa --regid=cognexa --init-groups \"$@\"", "--"]
CMD ["python", "backend/app.py"]

# ── Everywhere else ───────────────────────────────────────────
FROM cognexa
