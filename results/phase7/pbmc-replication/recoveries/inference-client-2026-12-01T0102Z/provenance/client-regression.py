"""Offline regression for a keepalive-closed grpclib connection.

Uses the installed release, real grpclib Connection.close/create_stream methods,
and a transport stub. No sockets, credentials, or Modal remote calls are used.
"""
import asyncio
import importlib.metadata
import json
from types import SimpleNamespace

from grpclib.client import Channel
from grpclib.config import Configuration
from grpclib.protocol import Connection
from h2.connection import H2Connection
from modal._utils.grpc_utils import ModalChannel


class Transport:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True

    def is_closing(self):
        return self.closed


def protocol():
    return SimpleNamespace(
        connection=Connection(H2Connection(), Transport(), config=Configuration()),
        handler=SimpleNamespace(connection_lost=False),
    )


async def check():
    channel = ModalChannel("invalid.example", ssl=False)
    checks = {}
    try:
        assert not channel._connected
        checks["no_protocol_is_disconnected"] = True
        first, replacement = protocol(), protocol()
        channel._protocol = first
        attempts = []

        async def fake_create_connection():
            attempts.append("new_connection")
            return replacement

        # All attempts to make a connection are replaced by this local fixture.
        channel._create_connection = fake_create_connection
        assert channel._connected
        assert await channel.__connect__() is first
        assert attempts == []
        checks["open_connection_is_reused"] = True

        # Keepalive closes the connection before the handler receives the later
        # connection_lost callback. This is the exact upstream PR 219 scenario.
        first.connection.close()
        assert first.handler.connection_lost is False
        assert Channel._connected.fget(channel) is True
        try:
            first.connection.create_stream()
        except AttributeError as error:
            assert str(error) == "'Connection' object has no attribute '_transport'"
            checks["unfixed_grpclib_reproduces_exact_exception"] = str(error)
        else:
            raise AssertionError("Closed connection unexpectedly created a stream")

        assert channel._connected is False
        assert await channel.__connect__() is replacement
        assert attempts == ["new_connection"]
        checks["released_modal_reconnects_after_keepalive_close"] = True

        replacement.handler.connection_lost = True
        assert channel._connected is False
        checks["handler_disconnect_is_still_detected"] = True
    finally:
        channel._protocol = None
        channel.close()
    return {
        "status": "pass",
        "network_calls": 0,
        "modal_version": importlib.metadata.version("modal"),
        "grpclib_version": importlib.metadata.version("grpclib"),
        "checks": checks,
        "limitation": "Reproduces the exact error and verifies the released fix; the failed historical CLI did not preserve a full traceback, so its keepalive trigger remains inferred.",
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(check()), indent=2, sort_keys=True))
