"""LKG1 packet framing for the Go listener. This module uses only the standard library."""

from __future__ import annotations

import socket
import struct

MAGIC = b"LKG1"
TYPE_VIDEO = 1
TYPE_AUDIO = 2
TYPE_END = 3
TYPE_ALIGNED = 4
ROW_SHIFTS = struct.Struct("!bb")
HEADER = struct.Struct("!4sBBHIQI")


def read_exact(sock: socket.socket, size: int) -> bytes | None:
    """Read exactly ``size`` bytes, or return None if the peer closes first."""

    chunks = []
    left = size
    while left:
        piece = sock.recv(left)
        if not piece:
            return None
        chunks.append(piece)
        left -= len(piece)
    return b"".join(chunks)


def recv_packet(sock: socket.socket):
    """Read one framed packet. Return None at a clean disconnect."""

    header = read_exact(sock, HEADER.size)
    if header is None:
        return None
    magic, kind, flags, _reserved, index, media_ms, length = HEADER.unpack(header)
    if magic != MAGIC:
        raise RuntimeError("bad packet magic")
    payload = read_exact(sock, length) if length else b""
    if payload is None:
        return None
    return kind, index, media_ms, payload, flags
