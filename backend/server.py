"""
Web Server
==========
Runs the app with waitress, so that the page loads reliably.

Windows can refuse some of the connections a browser tries to open (seen: 1 in
10). Two things help: connections stay open, unlike with Flask's own server, so
few are needed; and Cognexa answers at both addresses of "localhost", so that
the browser can try the second one when the first is refused.
"""

from __future__ import annotations

import logging

import waitress
from flask import Flask

logger = logging.getLogger(__name__)

# An answer can take a minute. Others must still be able to use the page.
THREADS = 8


def create_server(app: Flask, host: str, port: int):
    """Return a server that is listening, but not answering until run() is called."""
    if host in ("127.0.0.1", "localhost"):
        try:
            return _listen(app, f"127.0.0.1:{port} [::1]:{port}")
        except OSError:
            pass  # no IPv6 here, or the port is taken: then the next line says so
        host = "127.0.0.1"
    return _listen(app, f"[{host}]:{port}" if ":" in host else f"{host}:{port}")


def _listen(app: Flask, addresses: str):
    return waitress.create_server(
        app,
        listen=addresses,
        threads=THREADS,
        # The app itself refuses files that are too large, with a clear message.
        # Far larger ones are refused here, before they fill the disk.
        max_request_body_size=10 * app.config["MAX_CONTENT_LENGTH"],
    )


def run(app: Flask, host: str, port: int, debug: bool = False) -> None:
    """Serve the app until Ctrl+C is pressed."""
    if debug:
        logger.warning(
            "Debug mode uses Flask's own server, which closes every connection. "
            "If the page loads blank, set FLASK_DEBUG=0 in .env."
        )
        app.run(host=host, port=port, debug=True)
        return

    server = create_server(app, host, port)
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    logger.info("Cognexa is running at http://%s:%s (press Ctrl+C to stop)", shown, port)
    server.run()
