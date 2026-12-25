"""
Docker Check
=============
Builds Cognexa's image, starts it, and uses it like a visitor would. It runs
next to a Cognexa you already use: it has its own port and its own data, which
it deletes at the end. No AI requests are made.

Run (needs Docker, no Python packages):
    python tests/docker_check.py
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = "5099"
FLY = "cognexa-check-fly"
URL = f"http://127.0.0.1:{PORT}"
# Added to compose.yaml. Offline, so it only works if the image has the search models.
CHANGES = "services: {cognexa: {environment: {LLM_PROVIDER: stub, HF_HUB_OFFLINE: '1'}}}"
QUESTION = "How long does a written warning stay on file?"


# Keeps the login, like a browser does
BROWSER = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())


def compose(*args: str) -> str:
    command = ["docker", "compose", "-p", "cognexa-check", "-f", "compose.yaml", "-f", "-"]
    result = subprocess.run(
        [*command, *args], cwd=ROOT, env={**os.environ, "PORT": PORT},
        input=CHANGES, stdout=subprocess.PIPE, text=True, encoding="utf-8", check=True,
    )
    return result.stdout


def ask(path: str, body: bytes = None, kind: str = "application/json") -> str:
    request = urllib.request.Request(URL + path, data=body, headers={"Content-Type": kind})
    with BROWSER.open(request, timeout=60) as response:
        return response.read().decode("utf-8")


def upload(path: Path) -> None:
    head = f'--x\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n\r\n'
    ask("/api/upload", head.encode() + path.read_bytes() + b"\r\n--x--\r\n",
        "multipart/form-data; boundary=x")


def check_fly() -> None:
    """Start the version for Fly.io like it does: with storage that belongs to root."""
    subprocess.run(["docker", "build", "-q", "--target", "fly", "-t", "cognexa-fly", "."],
                   cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
    subprocess.run([
        "docker", "run", "-d", "--name", FLY, "--tmpfs", "/data:mode=755", "--memory", "2g",
        "--cpus", "1", "-e", "LLM_PROVIDER=stub", "-e", "HF_HUB_OFFLINE=1",
        "-p", f"127.0.0.1:{PORT}:5000", "cognexa-fly",
    ], stdout=subprocess.DEVNULL, check=True)
    start = time.monotonic()
    while True:
        try:
            ask("/api/health")
            break
        except OSError:
            if time.monotonic() - start > 180:
                raise
            time.sleep(1)
    print(f"      (the Fly.io version started in {time.monotonic() - start:.0f} s)")
    status = subprocess.run(["docker", "exec", FLY, "cat", "/proc/1/status"],
                            stdout=subprocess.PIPE, text=True, check=True).stdout
    ids = next(line for line in status.splitlines() if line.startswith("Uid:")).split()[1:]
    check("on Fly.io, it doesn't run as root", "0" not in ids)
    ask("/api/account", json.dumps({"name": "Visitor", "password": secrets.token_hex()}).encode())
    upload(ROOT / "evaluation" / "corpus" / "code-of-conduct.txt")
    check("on Fly.io, it can use the storage", "code-of-conduct" in ask("/api/documents"))


def check(what: str, passed: bool) -> None:
    print(f"{'ok  ' if passed else 'FAIL'}  {what}", flush=True)
    if not passed:
        raise SystemExit(1)


def main() -> None:
    try:
        compose("up", "--build", "--wait", "--wait-timeout", "180")
        check("the chat page is served", '<div id="root">' in ask("/"))

        try:
            ask("/api/documents")
            check("documents need a login", False)
        except urllib.error.HTTPError as error:
            check("documents need a login", error.code == 401)
        account = {"name": "Visitor", "password": secrets.token_hex()}
        ask("/api/account", json.dumps(account).encode())

        policy = ROOT / "evaluation" / "corpus" / "code-of-conduct.txt"
        upload(policy)
        answer = json.loads(ask("/api/chat", json.dumps(
            {"question": QUESTION, "session_id": "docker-check", "save": True,
             "include_chunks": True}).encode()))
        best = answer["results"][0]
        check("a question finds the uploaded document", "12 months" in best["text"])
        check("results are reranked", best.get("rerank_score") is not None)

        check("it doesn't run as root", compose("exec", "cognexa", "id", "-u").strip() != "0")
        files = compose("exec", "cognexa", "ls", "-A", "/app").split()
        check("the image has only the app", files == ["backend", "frontend", "requirements.txt"])

        start = time.monotonic()
        compose("stop")
        check("it stops by itself", time.monotonic() - start < 8)
        compose("down")
        compose("up", "--wait", "--wait-timeout", "180")
        check("the login is kept", '"Visitor"' in ask("/api/account"))
        check("documents are kept", policy.name in ask("/api/documents"))
        check("chats are kept", QUESTION in ask("/api/conversations/docker-check"))
        compose("down")
        check_fly()
    except BaseException:
        for name in ("cognexa-check-cognexa-1", FLY):
            subprocess.run(["docker", "logs", "--tail", "40", name])
        raise
    finally:
        compose("down", "--volumes")
        subprocess.run(["docker", "rm", "--force", "--volumes", FLY], capture_output=True)


if __name__ == "__main__":
    main()
