"""
Login
=====
Accounts over HTTP, and the check that everything else needs one.

Endpoints:
    GET  /api/account          — Who is logged in, how many questions they have
                                 left, and whether people can sign up
    POST /api/account          — Create an account, and log in
    PUT  /api/account/password — Change your password
    POST /api/login            — Log in
    POST /api/logout           — Log out
    GET  /api/people           — List accounts (admin)
    DELETE /api/people/<id>    — Delete an account with its chats (admin)
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from flask import Blueprint, Flask, Response, current_app, g, jsonify, request

from backend.accounts import LOGIN_DAYS, AccountError, AccountStore, User

from .routes import json_body

COOKIE = "cognexa_login"

# What works without logging in. Everything else doesn't, also when it is new.
PUBLIC = {
    "index", "assets", "api_index", "api.health",
    "accounts.show", "accounts.sign_up", "accounts.log_in", "accounts.log_out",
}

accounts_bp = Blueprint("accounts", __name__, url_prefix="/api")


class Attempts:
    """Counts wrong passwords, so that they can't be guessed by trying many."""

    def __init__(self, most: int = 5, minutes: int = 5) -> None:
        self._most = most
        self._seconds = minutes * 60
        self._wrong: Dict[Any, List[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, now: float) -> None:
        self._wrong = {
            key: times for key, times in self._wrong.items() if times[-1] > now - self._seconds
        }

    def wait(self, key: Any) -> int:
        """Minutes until this person may try again, or 0."""
        now = time.monotonic()
        with self._lock:
            self._recent(now)
            times = self._wrong.get(key, [])
            if len(times) < self._most:
                return 0
            return math.ceil((times[-1] + self._seconds - now) / 60)

    def failed(self, key: Any) -> None:
        with self._lock:
            self._wrong.setdefault(key, []).append(time.monotonic())

    def succeeded(self, key: Any) -> None:
        with self._lock:
            self._wrong.pop(key, None)


def require_login(
    app: Flask,
    accounts: AccountStore,
    sign_up: bool = True,
    origins: Sequence[str] = (),
    accounts_a_day: Optional[int] = None,
    address_header: str = "",
) -> None:
    """
    Let only people with an account use the app.

    ``sign_up`` lets anyone create one, but all of them together no more than
    ``accounts_a_day``. ``origins`` are other websites whose pages may send
    requests for the person who is logged in. ``address_header`` is where a
    proxy names the visitor's address. That proxy has to provide HTTPS.
    """
    app.config["ACCOUNTS"] = accounts
    app.config["SIGN_UP"] = sign_up
    app.config["ACCOUNTS_A_DAY"] = accounts_a_day
    app.config["LOGIN_ATTEMPTS"] = Attempts()
    app.config["ADDRESS_HEADER"] = address_header
    app.register_blueprint(accounts_bp)

    @app.before_request
    def check() -> Optional[Tuple[Response, int]]:
        g.user = None
        if request.method == "OPTIONS" or request.endpoint is None:
            return None  # a browser asking what is allowed, or a 404
        # Browsers say where a request comes from. Other websites must not be
        # able to delete things with this person's login.
        foreign = request.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none")
        if foreign and request.method not in ("GET", "HEAD"):
            if request.headers.get("Origin") not in origins:
                return jsonify({"error": "Requests from other websites aren't allowed."}), 403
        g.user = accounts.user_of(request.cookies.get(COOKIE))
        if g.user is None and request.endpoint not in PUBLIC:
            return jsonify({"error": "Log in first."}), 401
        return None

    @app.after_request
    def keep_private(response: Response) -> Response:
        if request.path.startswith("/api/"):
            # Or the next person at this browser could go back to it
            response.headers.setdefault("Cache-Control", "no-store")
        return response


def _logged_in(user: User, status: int = 200) -> Tuple[Response, int]:
    response = jsonify({"user": user})
    response.set_cookie(
        COOKIE,
        current_app.config["ACCOUNTS"].log_in(user["id"]),
        max_age=LOGIN_DAYS * 86400,
        httponly=True,  # scripts can't read it
        samesite="Strict",  # other websites can't use it
        # Only over HTTPS. The web server drops X-Forwarded-Proto, but whoever sets
        # up a proxy tells Cognexa so.
        secure=request.is_secure or bool(current_app.config["ADDRESS_HEADER"]),
    )
    return response, status


def _name_and_password() -> Tuple[str, str]:
    data = json_body()
    values = data.get("name"), data.get("password")
    if not all(isinstance(value, str) and value for value in values):
        raise AccountError("Fill in a name and a password.")
    return values


def _check_password(
    name: str, password: str, wrong: str
) -> Tuple[Optional[User], Optional[Tuple[Response, int]]]:
    """Return the account, or the response that says why not."""
    attempts = current_app.config["LOGIN_ATTEMPTS"]
    header = current_app.config["ADDRESS_HEADER"]
    address = (header and request.headers.get(header)) or request.remote_addr
    key = (address, name.strip().casefold())
    minutes = attempts.wait(key)
    if minutes:
        unit = "minute" if minutes == 1 else "minutes"
        message = f"Too many wrong passwords. Try again in {minutes} {unit}."
        return None, (jsonify({"error": message}), 429)
    user = current_app.config["ACCOUNTS"].check(name, password)
    if user is None:
        attempts.failed(key)
        return None, (jsonify({"error": wrong}), 403)
    attempts.succeeded(key)
    return user, None


@accounts_bp.errorhandler(AccountError)
def account_error(error: AccountError):
    return jsonify({"error": str(error)}), error.status


@accounts_bp.route("/account", methods=["GET"])
def show():
    first = current_app.config["ACCOUNTS"].is_empty()
    limits = current_app.config.get("LIMITS")
    return jsonify({
        "user": g.user,
        "questions": limits.state(g.user) if limits and g.user else None,
        "first": first,
        "sign_up": first or current_app.config["SIGN_UP"],
    }), 200


@accounts_bp.route("/account", methods=["POST"])
def sign_up():
    name, password = _name_and_password()
    user = current_app.config["ACCOUNTS"].create(
        name,
        password,
        only_first=not current_app.config["SIGN_UP"],
        most_a_day=current_app.config["ACCOUNTS_A_DAY"],
    )
    return _logged_in(user, 201)


@accounts_bp.route("/login", methods=["POST"])
def log_in():
    name, password = _name_and_password()
    user, problem = _check_password(name, password, "The name or the password is wrong.")
    return problem if user is None else _logged_in(user)


@accounts_bp.route("/logout", methods=["POST"])
def log_out():
    current_app.config["ACCOUNTS"].log_out(request.cookies.get(COOKIE))
    response = jsonify({"message": "Logged out"})
    response.delete_cookie(COOKIE)
    return response, 200


@accounts_bp.route("/account/password", methods=["PUT"])
def change_password():
    data = json_body()
    old, new = data.get("password"), data.get("new_password")
    if not isinstance(old, str) or not isinstance(new, str):
        raise AccountError("Fill in your password and a new one.")
    user, problem = _check_password(g.user["name"], old, "Your current password is wrong.")
    if user is None:
        return problem
    current_app.config["ACCOUNTS"].set_password(user["id"], new)
    return _logged_in(user)


@accounts_bp.route("/people", methods=["GET"])
def people():
    if not g.user["admin"]:
        return jsonify({"error": "Only the admin can see this."}), 403
    return jsonify({"people": current_app.config["ACCOUNTS"].list()}), 200


@accounts_bp.route("/people/<int:user_id>", methods=["DELETE"])
def delete_person(user_id: int):
    if not g.user["admin"]:
        return jsonify({"error": "Only the admin can do this."}), 403
    if user_id == g.user["id"]:
        return jsonify({"error": "You can't delete your own account."}), 400
    if not current_app.config["ACCOUNTS"].delete(user_id):
        return jsonify({"error": "This account doesn't exist any more."}), 404
    return jsonify({"message": "Account deleted", "id": user_id}), 200
