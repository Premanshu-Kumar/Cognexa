"""
Web Page
========
Serves the built React page (frontend/dist) next to the API, so that one
program is enough to run Cognexa.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

from flask import Flask, jsonify, send_from_directory

logger = logging.getLogger(__name__)


def register_frontend(app: Flask, folder: str, api_info: Dict[str, Any]) -> None:
    """
    Serve the page at "/" and a description of the API at "/api".

    Until the page is built, "/" describes the API and says how to build it.
    """

    @app.route("/api")
    def api_index():
        return jsonify(api_info)

    @app.route("/")
    def index():
        if os.path.isfile(os.path.join(folder, "index.html")):
            return send_from_directory(folder, "index.html")
        return jsonify({
            **api_info,
            "page": "Not built yet. Run 'npm install' and 'npm run build' in frontend/.",
        })

    @app.route("/assets/<path:name>")
    def assets(name: str):
        return send_from_directory(os.path.join(folder, "assets"), name)
