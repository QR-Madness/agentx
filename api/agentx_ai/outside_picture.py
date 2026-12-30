"""A picture from another site, fetched for a message once its reader has asked for it.

The client's pages load nothing from elsewhere (the policy in ``client/index.html``): a message can
repeat what any page or document says, so showing it contacts nobody else. Such a picture waits for
a click that names its site. This fetches it from that site alone: if the site sends the request on
to another one, the reader is asked about that one, too.

Only from public addresses, whatever ``providers.policy`` allows for model servers: a click on a
picture says nothing about the network this server stands in.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import httpx

MAX_BYTES = 10 * 1024 * 1024
MAX_HOPS = 4  # the address itself and three redirects
MAX_SECONDS = 20
_AT_ONCE = asyncio.Semaphore(6)  # one click can ask for every picture of a long message
# A slow name holds its thread for as long as it likes. These are not the few that the API shares.
_LOOKUPS = ThreadPoolExecutor(6, thread_name_prefix="outside-picture")
_PUBLIC_IPV6 = ipaddress.ip_network("2000::/3")  # beside it, some addresses stand for a private IPv4 one
_PICTURE = re.compile(r"image/[a-z0-9.+-]+")
_HEADERS = {
    "Accept": "image/*",
    "Accept-Encoding": "identity",
    "User-Agent": "Mozilla/5.0 (compatible; AgentX; +https://github.com/QR-Madness/agentx)",
}


class NoPicture(Exception):
    """Why there is none, in words for the reader."""


class Elsewhere(Exception):
    """The site sends the request on to another one, whose address this is."""


async def _resolve(host: str, port: int) -> list[str]:
    """Every address of a host, the one to use first."""
    look_up = partial(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    found = await asyncio.get_running_loop().run_in_executor(_LOOKUPS, look_up)
    return [str(entry[4][0]) for entry in found]


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return ip.is_global and not ip.is_multicast and (ip.version == 4 or ip in _PUBLIC_IPV6)


async def _public_address(host: str, port: int) -> str:
    """The address to connect to. One private address among a host's is enough to refuse it."""
    try:
        addresses = await _resolve(host, port)
    except (OSError, UnicodeError):
        addresses = []
    if not addresses:
        raise NoPicture(f"{host} was not found.")
    if not all(_is_public(address) for address in addresses):
        raise NoPicture(f"{host} is not a public address.")
    return addresses[0]


async def fetch(url: str) -> tuple[bytes, str]:
    """The picture's bytes and its type."""
    try:
        target = asked = httpx.URL(url)
        async with (
            _AT_ONCE,
            asyncio.timeout(MAX_SECONDS),
            httpx.AsyncClient(timeout=MAX_SECONDS, trust_env=False) as client,
        ):
            for _ in range(MAX_HOPS):
                if target.scheme not in ("http", "https") or not target.host:
                    raise NoPicture("Only addresses with http or https can be shown.")
                if target.netloc != asked.netloc:
                    raise Elsewhere(str(target))
                host = target.raw_host.decode("ascii")
                address = await _public_address(host, target.port or (443 if target.scheme == "https" else 80))
                # Connected to the address that was checked: asked again, the name could lead elsewhere.
                async with client.stream(
                    "GET",
                    target.copy_with(host=address, username="", password="", fragment=None),
                    headers={**_HEADERS, "Host": target.netloc.decode("ascii")},
                    extensions={"sni_hostname": host},
                ) as answer:
                    if answer.has_redirect_location:
                        target = target.join(answer.headers["location"])
                        continue
                    return await _read(answer)
            raise NoPicture("The site sends the request from one address to the next.")
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, ValueError) as e:
        raise NoPicture("The site did not answer.") from e


async def _read(answer: httpx.Response) -> tuple[bytes, str]:
    if not answer.is_success:
        raise NoPicture(f"The site answered with {answer.status_code}.")
    kind = answer.headers.get("content-type", "").partition(";")[0].strip().lower()
    packed = answer.headers.get("content-encoding", "identity").lower() != "identity"
    if packed or not _PICTURE.fullmatch(kind):
        raise NoPicture("There is no picture at this address.")
    body, pieces = bytearray(), 0
    async for piece in answer.aiter_raw():
        body += piece
        pieces += 1
        if len(body) > MAX_BYTES:
            raise NoPicture("The picture is too large.")
        # Endless pieces of a byte each would leave the API no time for anybody else.
        if pieces > 1_000 + len(body) // 500:
            raise NoPicture("The site sends the picture in too many pieces.")
    return bytes(body), kind
