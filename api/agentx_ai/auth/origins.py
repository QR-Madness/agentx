"""Which browser pages may use the API.

A browser names the page a request comes from in its ``Origin`` header. One list answers two
questions about such a page: whether its scripts may read an answer (the CORS headers), and whether
its requests may change anything (``write_origin_middleware``). The list is the CORS package's own
(``agentx_api/allowed_origins.py`` fills it), so the two answers cannot differ.

A program that is no browser sends no ``Origin`` and is not asked: the sign-in decides about it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import SplitResult, urlsplit

from asgiref.sync import iscoroutinefunction
from corsheaders.conf import conf
from corsheaders.middleware import CorsMiddleware
from django.core.exceptions import DisallowedHost
from django.http import HttpRequest, JsonResponse
from django.utils.decorators import sync_and_async_middleware

_READS = frozenset({"GET", "HEAD", "OPTIONS"})
_DEFAULT_PORT = {"http": ":80", "https": ":443"}
# Only its two questions are asked: which origins the settings list, and what the signal adds.
_cors = CorsMiddleware(lambda request: JsonResponse({}))


def _parsed(origin: str) -> SplitResult | None:
    """An origin as a browser writes it: a scheme and a host."""
    try:
        url = urlsplit(origin)
        url.port  # noqa: B018 - a port that is no number raises here
    except ValueError:
        return None
    if not url.scheme or not url.hostname:
        return None
    return url


def _is_the_api_itself(url: SplitResult, request: HttpRequest) -> bool:
    """A page that the API's own address serves."""
    default = _DEFAULT_PORT.get(url.scheme)
    if default is None:
        return False
    try:
        host = request.get_host()
    except DisallowedHost:
        return False
    return url.netloc.lower().removesuffix(default) == host.lower().removesuffix(default)


def may_use(request: HttpRequest) -> bool:
    """Whether the page that sent this request is one of the API's own clients."""
    origin = request.META.get("HTTP_ORIGIN", "")
    url = _parsed(origin)
    if url is None:  # also "null": a sandboxed frame, a file, a redirect from elsewhere
        return False
    return bool(
        conf.CORS_ALLOW_ALL_ORIGINS
        or _cors.origin_found_in_white_lists(origin, url)
        or _cors.check_signal(request)
        or _is_the_api_itself(url, request)
    )


def _refusal(request: HttpRequest) -> JsonResponse | None:
    if request.method in _READS or "HTTP_ORIGIN" not in request.META or not request.path_info.startswith("/api/"):
        return None
    if may_use(request):
        return None
    return JsonResponse(
        {
            "error": (
                "This page is not among the API's allowed origins, so it cannot change anything here. "
                "To allow it, add its address to CORS_ALLOWED_ORIGINS."
            ),
            "status": "forbidden",
        },
        status=403,
    )


@sync_and_async_middleware
def write_origin_middleware(get_response: Callable[[HttpRequest], Any]) -> Callable[[HttpRequest], Any]:
    """A request that changes something comes from one of the API's own clients, or from no page."""
    if iscoroutinefunction(get_response):

        async def for_async(request: HttpRequest) -> Any:
            refusal = _refusal(request)
            if refusal is not None:
                return refusal
            answer: Awaitable[Any] = get_response(request)
            return await answer

        return for_async

    def for_sync(request: HttpRequest) -> Any:
        return _refusal(request) or get_response(request)

    return for_sync
