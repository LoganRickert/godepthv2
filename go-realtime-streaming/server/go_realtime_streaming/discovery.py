"""UDP `DISC` discovery for Looking Glass Go devices on the local network."""

from __future__ import annotations

import json
import socket
import time
from dataclasses import dataclass
from typing import Any

STX = 0x07
DISCOVERY_PORT = 8059


class DiscoveryError(RuntimeError):
    """Raised when a discovery reply cannot be parsed."""


@dataclass(frozen=True)
class DiscoveredGo:
    """One Go that answered a `DISC` broadcast."""

    host: str
    label: str
    reply: dict[str, Any]


def encode_frame(obj: dict[str, Any]) -> bytes:
    """Encode one Looking Glass command frame."""

    text = json.dumps(obj, separators=(",", ":"))
    return bytes((STX,)) + text.encode("utf-8") + b"\r"


def parse_frame(raw: bytes) -> dict[str, Any]:
    """Parse one Looking Glass reply frame into a JSON object."""

    text = raw.decode("utf-8", errors="replace").strip("\x00")
    if text.startswith(chr(STX)):
        text = text[1:]
    text = text.strip("\r\n")
    if not text:
        raise DiscoveryError("empty device reply")
    try:
        body = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DiscoveryError(f"device reply is not JSON: {text!r}") from exc
    if not isinstance(body, dict):
        raise DiscoveryError("device reply is not a JSON object")
    return body


def reply_value(body: dict[str, Any]) -> Any:
    """Return the `msg.val` payload from a discovery reply when it is present."""

    msg = body.get("msg")
    if isinstance(msg, dict):
        return msg.get("val")
    return None


def device_label(host: str, body: dict[str, Any]) -> str:
    """Build a dropdown label from a discovery reply and the reply address."""

    value = reply_value(body)
    name = ""
    if isinstance(value, dict):
        for key in ("hostname", "name", "device", "serial"):
            item = value.get(key)
            if item:
                name = str(item)
                break
    elif isinstance(value, str) and value.strip():
        name = value.strip()
    if name and name != host:
        return f"{name} ({host})"
    return host


def parse_disc_reply(raw: bytes, host: str) -> DiscoveredGo:
    """Parse one UDP `DISC` reply into a discovered device."""

    body = parse_frame(raw)
    return DiscoveredGo(host=host, label=device_label(host, body), reply=body)


def discover(timeout: float = 2.0, port: int = DISCOVERY_PORT) -> list[DiscoveredGo]:
    """Broadcast `DISC` and collect unique replies until the timeout expires.

    The first reply ends the wait after a short quiet period, so a Go that
    answers immediately does not hold the caller for the full timeout.
    """

    payload = encode_frame({"cmd": "DISC", "rid": 1})
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    found: list[DiscoveredGo] = []
    seen: set[str] = set()
    deadline = time.monotonic() + timeout
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind(("", 0))
        sock.sendto(payload, ("255.255.255.255", port))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            sock.settimeout(remaining)
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                break
            host = addr[0]
            if host in seen:
                continue
            seen.add(host)
            try:
                found.append(parse_disc_reply(data, host))
            except DiscoveryError:
                continue
            deadline = min(deadline, time.monotonic() + 0.25)
    finally:
        sock.close()
    return found
