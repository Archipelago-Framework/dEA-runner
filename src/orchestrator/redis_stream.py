from __future__ import annotations

import queue
import threading
import time

import redis
from redis.backoff import NoBackoff
from redis.exceptions import (
    AuthenticationError,
    AuthorizationError,
    OutOfMemoryError,
    ReadOnlyError,
    ResponseError,
    TryAgainError,
)
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from redis.retry import Retry

from archipelago_logging import RecordKind, Sink

BATCH_RECORDS = 200
BATCH_SECONDS = 0.15

_POLL_SECONDS = 0.25
_FIRST_BACKOFF_SECONDS = 0.1
_MAX_BACKOFF_SECONDS = 2.0
_SEARCH_CHUNK = 1000


def stream_key(run_id: str) -> str:
    return f"run:{run_id}:runner_logs"


class BrokerError(RuntimeError):
    pass


def ping_broker(url: str, timeout: float) -> None:
    client = redis.Redis.from_url(url, socket_timeout=timeout, socket_connect_timeout=timeout, retry=Retry(NoBackoff(), 0))
    gives_up_at = time.monotonic() + timeout
    backoff = _FIRST_BACKOFF_SECONDS
    try:
        while True:
            try:
                client.ping()
                return
            except (AuthenticationError, AuthorizationError) as exc:
                raise BrokerError(f"Redis refused the runner's credentials: {exc}") from exc
            except (RedisConnectionError, RedisTimeoutError) as exc:
                now = time.monotonic()
                if now >= gives_up_at:
                    raise BrokerError(f"cannot reach Redis within {timeout:g} s: {exc}") from exc
                time.sleep(min(backoff, gives_up_at - now))
                backoff = min(backoff * 2, _MAX_BACKOFF_SECONDS)
            except ResponseError as exc:
                raise BrokerError(f"Redis refused the runner: {exc}") from exc
    finally:
        client.close()


def stream_length(url: str, key: str, timeout: float) -> int:
    client = redis.Redis.from_url(url, socket_timeout=timeout, socket_connect_timeout=timeout, retry=Retry(NoBackoff(), 0))
    try:
        return int(client.xlen(key))
    except redis.RedisError as exc:
        raise BrokerError(f"cannot read {key}: {exc}") from exc
    finally:
        client.close()


class _Retryable(Exception):
    def __init__(self, cause: Exception) -> None:
        super().__init__(str(cause))
        self.cause = cause


# The batch was sent, but whether Redis applied it is unknown.
class _LostReply(_Retryable):
    def __init__(self, cause: Exception, client_id: int) -> None:
        super().__init__(cause)
        self.client_id = client_id


# Queued behind the records it covers and reached once Redis has acknowledged them all.
class _Barrier:
    def __init__(self, closing: bool) -> None:
        self.closing = closing
        self.reached = threading.Event()


# Appends one emitter's records to the stream exactly once, in the order written.
# One buffer, one thread and one connection keep that order.
# A transaction lands whole or not at all, so finding a batch's first record proves it all landed.
# redis-py's own retry is off because it resends without knowing whether the first try was applied.
class RedisStreamWriter(Sink):
    def __init__(
        self,
        url: str,
        key: str,
        *,
        buffer_records: int,
        stall_seconds: float,
        socket_timeout: float | None = None,
        batch_records: int = BATCH_RECORDS,
        batch_seconds: float = BATCH_SECONDS,
    ) -> None:
        super().__init__()
        self.key = key
        self._stall_seconds = stall_seconds
        # A reply blocked for longer than the stall budget is already a stall.
        socket_timeout = socket_timeout if socket_timeout is not None else min(5.0, stall_seconds)
        self._batch_records = batch_records
        self._batch_seconds = batch_seconds
        pool = redis.ConnectionPool.from_url(
            url,
            socket_timeout=socket_timeout,
            socket_connect_timeout=socket_timeout,
            retry=Retry(NoBackoff(), 0),
            decode_responses=True,
        )
        self._connection = pool.make_connection()
        self._client_id: int | None = None
        self._last_id: str | None = None
        self._queue: queue.Queue[tuple[str, str] | _Barrier] = queue.Queue(maxsize=buffer_records)
        self._failure: BrokerError | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._pump, name="archipelago-redis-writer", daemon=True)
        self._thread.start()

    def write(self, line: str, kind: RecordKind) -> None:
        self._raise_if_closed()
        self._put((kind.value, line))

    def flush(self) -> None:
        self._raise_if_closed()
        self._await(_Barrier(closing=False))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._await(_Barrier(closing=True))
        finally:
            self._thread.join(timeout=self._stall_seconds)

    def _put(self, item: tuple[str, str] | _Barrier) -> None:
        while True:
            self.raise_if_failed()
            try:
                self._queue.put(item, timeout=_POLL_SECONDS)
                return
            except queue.Full:
                continue

    def _await(self, barrier: _Barrier) -> None:
        self._put(barrier)
        while not barrier.reached.wait(_POLL_SECONDS):
            self.raise_if_failed()

    @property
    def failed(self) -> bool:
        return self._failure is not None

    def raise_if_failed(self) -> None:
        if self._failure is not None:
            raise self._failure

    def _raise_if_closed(self) -> None:
        if self._closed:
            raise RuntimeError(f"the writer for {self.key} is closed")

    def _pump(self) -> None:
        try:
            while True:
                batch, barrier = self._next_batch()
                if batch and not self._deliver(batch):
                    return
                if barrier is not None:
                    barrier.reached.set()
                    if barrier.closing:
                        return
        except Exception as exc:
            self._fail(f"the writer for {self.key} stopped: {exc!r}", exc)
        finally:
            self._disconnect()

    def _next_batch(self) -> tuple[list[tuple[str, str]], _Barrier | None]:
        item = self._queue.get()
        if isinstance(item, _Barrier):
            return [], item
        batch = [item]
        closes_at = time.monotonic() + self._batch_seconds
        while len(batch) < self._batch_records:
            remaining = closes_at - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = self._queue.get(timeout=remaining)
            except queue.Empty:
                break
            if isinstance(item, _Barrier):
                return batch, item
            batch.append(item)
        return batch, None

    def _deliver(self, batch: list[tuple[str, str]]) -> bool:
        gives_up_at = time.monotonic() + self._stall_seconds
        backoff = _FIRST_BACKOFF_SECONDS
        unresolved: int | None = None  # a connection that sent this batch and lost the reply
        while True:
            try:
                if unresolved is not None:
                    if self._landed(batch, unresolved):
                        return True
                    unresolved = None
                self._append(batch)
                return True
            except _LostReply as lost:
                unresolved = lost.client_id
                self._note(lost.cause)
            except _Retryable as retryable:
                self._note(retryable.cause)
            except BrokerError as error:
                self._failure = error
                return False
            now = time.monotonic()
            if now >= gives_up_at:
                undelivered = len(batch) + self._queue.qsize()
                self._fail(
                    f"no record reached Redis stream {self.key} for {self._stall_seconds:g} s, "
                    f"with about {undelivered} waiting; last error: {self.stats.last_error}"
                )
                return False
            time.sleep(min(backoff, gives_up_at - now))
            backoff = min(backoff * 2, _MAX_BACKOFF_SECONDS)

    def _append(self, batch: list[tuple[str, str]]) -> None:
        self._connect()
        sent_on = self._client_id
        commands = [
            ("MULTI",),
            *(("XADD", self.key, "NOMKSTREAM", "*", "kind", kind, "data", line) for kind, line in batch),
            ("EXEC",),
        ]
        try:
            self._connection.send_packed_command(self._connection.pack_commands(commands))
            replies = [self._reply() for _ in commands]
        except (AuthenticationError, AuthorizationError) as exc:
            raise BrokerError(f"Redis refused the runner's credentials: {exc}") from exc
        except (RedisConnectionError, RedisTimeoutError) as exc:
            self._disconnect()
            raise _LostReply(exc, sent_on) from exc

        outcome = replies[-1]
        if isinstance(outcome, ResponseError):
            # EXECABORT: a command was refused while being queued, so none of them ran.
            cause = next((reply for reply in replies if isinstance(reply, ResponseError)), outcome)
            raise self._classify(cause) from cause
        refused = [reply for reply in outcome if isinstance(reply, ResponseError)]
        if refused:
            raise BrokerError(f"Redis refused records for {self.key}: {refused[0]}") from refused[0]
        if any(reply is None for reply in outcome):
            raise BrokerError(f"Redis stream {self.key} does not exist")
        self._acknowledge(batch, outcome[-1])

    # Kills the old connection first, so a batch still queued on it can never run later.
    def _landed(self, batch: list[tuple[str, str]], client_id: int) -> bool:
        self._command("CLIENT", "KILL", "ID", client_id)  # 0 when that connection is already gone
        first, last = batch[0][1], batch[-1][1]
        start = f"({self._last_id}" if self._last_id is not None else "-"
        found_first = False
        while True:
            entries = self._command("XRANGE", self.key, start, "+", "COUNT", _SEARCH_CHUNK)
            for entry_id, fields in entries:
                data = dict(zip(fields[::2], fields[1::2])).get("data")
                found_first = found_first or data == first
                if found_first and data == last:
                    self._acknowledge(batch, entry_id)
                    return True
            if len(entries) < _SEARCH_CHUNK:
                if found_first:
                    raise BrokerError(f"part of a batch is in {self.key}, which a transaction cannot leave")
                return False
            start = f"({entries[-1][0]}"

    def _command(self, *args: object) -> object:
        self._connect()
        try:
            self._connection.send_command(*args)
            return self._connection.read_response()
        except (RedisConnectionError, RedisTimeoutError) as exc:
            self._disconnect()
            raise _Retryable(exc) from exc
        except ResponseError as exc:
            raise self._classify(exc) from exc

    def _connect(self) -> None:
        if self._client_id is not None:
            return
        try:
            self._connection.connect()
            self._connection.send_command("CLIENT", "ID")
            self._client_id = int(self._connection.read_response())
        except (AuthenticationError, AuthorizationError) as exc:
            raise BrokerError(f"Redis refused the runner's credentials: {exc}") from exc
        except (RedisConnectionError, RedisTimeoutError) as exc:
            self._disconnect()
            raise _Retryable(exc) from exc
        except ResponseError as exc:
            raise self._classify(exc) from exc

    def _disconnect(self) -> None:
        self._connection.disconnect()
        self._client_id = None

    # Returns an error reply instead of raising it, so the remaining replies can be read.
    def _reply(self) -> object:
        try:
            return self._connection.read_response()
        except ResponseError as exc:
            return exc

    # Redis refused the transaction, so it did not run, and these causes can clear by themselves.
    def _classify(self, exc: ResponseError) -> Exception:
        transient = isinstance(exc, (OutOfMemoryError, ReadOnlyError, TryAgainError))
        if transient or str(exc).startswith(("BUSY ", "MASTERDOWN ", "NOREPLICAS ")):
            return _Retryable(exc)
        return BrokerError(f"Redis refused records for {self.key}: {exc}")

    def _acknowledge(self, batch: list[tuple[str, str]], last_entry_id: str) -> None:
        self._last_id = last_entry_id
        self.stats.written += len(batch)

    def _note(self, exc: Exception) -> None:
        self.stats.errors += 1
        self.stats.last_error = f"{type(exc).__name__}: {exc}"

    def _fail(self, message: str, cause: Exception | None = None) -> None:
        failure = BrokerError(message)
        failure.__cause__ = cause
        self._failure = failure
