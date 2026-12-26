from __future__ import annotations

import json
import socket
from typing import Any, Iterator


class ProtocolError(RuntimeError):
    pass


class Op:
    TIME = "time"
    READY = "ready"
    MIGRATE = "migrate"
    POLL = "poll"
    HEARTBEAT = "heartbeat"
    BYE = "bye"


def encode(message: dict[str, Any]) -> bytes:
    return (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")


def send_message(sock: socket.socket, message: dict[str, Any]) -> None:
    sock.sendall(encode(message))


def recv_message(reader: Any) -> dict[str, Any]:
    line = reader.readline()
    if not line:
        raise ProtocolError("connection closed by peer")
    try:
        message = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"malformed control message: {line[:200]!r}") from exc
    if not isinstance(message, dict):
        raise ProtocolError(f"control message must be a JSON object, got {type(message).__name__}")
    return message


def iter_messages(reader: Any) -> Iterator[dict[str, Any]]:
    while True:
        try:
            yield recv_message(reader)
        except ProtocolError:
            return
