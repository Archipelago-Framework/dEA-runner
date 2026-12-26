import socket
import time

import pytest

from archipelago_logging import RecordKind
from orchestrator.redis_stream import BrokerError, RedisStreamWriter, ping_broker, stream_length


def test_an_unreachable_broker_fails_the_writer_after_the_stall_threshold():
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    writer = RedisStreamWriter(f"redis://127.0.0.1:{port}/0", "test-unreachable", buffer_records=1000, stall_seconds=1, socket_timeout=0.5)
    writer.write('{"type": "evaluation", "emitter": "island:0", "seq": 0}', RecordKind.ROW)
    with pytest.raises(BrokerError, match="no record reached Redis stream") as caught:
        writer.flush()
    assert "ConnectionError" in str(caught.value)


def test_ping_broker_fails_after_its_timeout_when_nothing_listens():
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    started = time.monotonic()
    with pytest.raises(BrokerError, match="cannot reach Redis within 1 s"):
        ping_broker(f"redis://127.0.0.1:{port}/0", timeout=1)
    assert time.monotonic() - started < 5


def test_stream_length_fails_after_its_timeout_when_redis_stops_answering():
    with socket.create_server(("127.0.0.1", 0)) as silent:
        started = time.monotonic()
        with pytest.raises(BrokerError, match="cannot read"):
            stream_length(f"redis://127.0.0.1:{silent.getsockname()[1]}/0", "test-silent", timeout=0.5)
        assert time.monotonic() - started < 5
