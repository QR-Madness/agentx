"""The browser pages that may use the API, from the environment (``settings.py`` calls this).

Plain functions with no Django in them, so the settings can import them and a test can ask them.
"""

from __future__ import annotations

# The desktop app's own pages, always allowed:
#   tauri://localhost       desktop (macOS, Windows, Linux custom scheme)
#   http://tauri.localhost  Android WebView (http scheme, not the custom one)
#   https://tauri.localhost Android WebView, HTTPS builds
TAURI_ORIGINS = ("tauri://localhost", "http://tauri.localhost", "https://tauri.localhost")
TAURI_ORIGIN = r"^https?://tauri\.localhost/?$"  # with and without the trailing slash
# The web client's own dev server.
DEV_ORIGINS = ("http://localhost:1420", "http://127.0.0.1:1420")
# A page that this machine itself serves, on any port. Not the local network: a page of another
# device there is a stranger's. A website never matches, because it has a name of its own.
LOOPBACK_ORIGIN = r"^https?://(localhost|([a-z0-9-]+\.)+localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$"


def origin_lists(named: str, debug: bool, public_host: str = "") -> tuple[list[str], list[str]]:
    """``(CORS_ALLOWED_ORIGINS, CORS_ALLOWED_ORIGIN_REGEXES)``.

    ``named`` is the ``CORS_ALLOWED_ORIGINS`` variable, a comma-separated list. Where it is set, it
    is the whole list beside the desktop app's origins. Where it is not, the web client's dev
    server is allowed, and in ``debug`` every page that this machine itself serves.
    """
    listed: list[str] = [origin.strip() for origin in named.split(",") if origin.strip()]
    patterns = [TAURI_ORIGIN]
    if not listed:
        listed = list(DEV_ORIGINS)
        if debug:
            patterns.append(LOOPBACK_ORIGIN)
    if public_host:
        listed.append(f"https://{public_host}")
    return list(dict.fromkeys([*listed, *TAURI_ORIGINS])), patterns
