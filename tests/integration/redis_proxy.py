from __future__ import annotations

import socket
import threading


def _close(*sockets: socket.socket) -> None:
    for sock in sockets:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()


class _Link:
    def __init__(self, client: socket.socket, upstream: socket.socket) -> None:
        self.client = client
        self.upstream = upstream
        self.sever: str | None = None


# Relays TCP to Redis and can sever the next transaction in one of three ways.
# lose_next_request drops it before Redis sees it, and lose_next_reply drops Redis's answer.
# strand_next leaves Redis holding it on a silent connection, as in a network partition.
class SeveringProxy:
    _EXEC = b"*1\r\n$4\r\nEXEC\r\n"

    def __init__(self, upstream_port: int) -> None:
        self._upstream_port = upstream_port
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        self.transactions_forwarded = 0
        self._sever: str | None = None
        self._links: list[_Link] = []
        threading.Thread(target=self._accept, daemon=True).start()

    def lose_next_request(self) -> None:
        self._sever = "request"

    def lose_next_reply(self) -> None:
        self._sever = "reply"

    def strand_next(self) -> None:
        self._sever = "strand"

    def close(self) -> None:
        self._listener.close()
        for link in self._links:
            _close(link.client, link.upstream)

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            link = _Link(client, socket.create_connection(("127.0.0.1", self._upstream_port)))
            self._links.append(link)
            threading.Thread(target=self._requests, args=(link,), daemon=True).start()
            threading.Thread(target=self._replies, args=(link,), daemon=True).start()

    def _requests(self, link: _Link) -> None:
        tail = b""
        try:
            while chunk := link.client.recv(65536):
                window = tail + chunk
                tail = window[-(len(self._EXEC) - 1) :]
                if self._EXEC in window:
                    sever, self._sever = self._sever, None
                    if sever == "request":
                        return  # Redis discards a transaction whose connection closes before EXEC
                    link.sever = sever
                    self.transactions_forwarded += 1
                link.upstream.sendall(chunk)
        except OSError:
            pass
        finally:
            _close(link.client)
            if link.sever != "strand":
                _close(link.upstream)

    def _replies(self, link: _Link) -> None:
        swallowed = False
        try:
            while True:
                link.upstream.settimeout(0.2 if swallowed and link.sever == "reply" else None)
                try:
                    chunk = link.upstream.recv(65536)
                except socket.timeout:
                    return  # Redis has replied in full, and the writer never hears it
                if not chunk:
                    return
                if link.sever is not None:
                    swallowed = True
                    continue
                link.client.sendall(chunk)
        except OSError:
            pass
        finally:
            _close(link.client, link.upstream)
