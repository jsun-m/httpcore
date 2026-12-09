"""End-to-end verifiers: a cancelled request must never leave a connection behind in an
httpcore AsyncConnectionPool.

Every test runs a real local HTTP/1.1 server on 127.0.0.1 and real sockets. After the
scenario, it checks:

  1. no connection in the pool is "stuck": not idle and not closed, while no request is
     in flight (a stuck connection holds a pool slot forever);
  2. the server sees no more open sockets than the pool holds idle connections (a NEW-state
     orphan holds an open socket);
  3. a probe request with a 1 s pool timeout succeeds (the pool is usable).

Choose the implementation with HC_IMPL=httpcore (default) or HC_IMPL=httpcore2.
"""
import asyncio
import contextlib
import importlib
import os
import random

import anyio
import pytest

IMPL = os.environ.get("HC_IMPL", "httpcore")
httpcore = importlib.import_module(IMPL)
httpx = importlib.import_module("httpx2" if IMPL == "httpcore2" else "httpx")

TIMEOUT = {"connect": 2.0, "read": 2.0, "write": 2.0, "pool": 2.0}


# ---------------------------------------------------------------------------- server

class Server:
    """A keep-alive HTTP/1.1 server. Path /slow waits `delay` before answering, /close
    answers with Connection: close, /body sends headers then dribbles the body."""

    def __init__(self, delay=0.05):
        self.delay = delay
        self.open_sockets = 0
        self.port = None
        self._server = None

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._server.wait_closed(), 1)

    @property
    def base(self):
        return f"http://127.0.0.1:{self.port}"

    async def _serve(self, reader, writer):
        self.open_sockets += 1
        try:
            while True:
                head = b""
                while b"\r\n\r\n" not in head:
                    chunk = await reader.read(4096)
                    if not chunk:
                        return
                    head += chunk
                path = head.split(b" ", 2)[1]
                if path.startswith(b"/slow"):
                    await asyncio.sleep(self.delay)
                if path.startswith(b"/body"):
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
                    for _ in range(100):
                        writer.write(b"x" * 10)
                        await writer.drain()
                        await asyncio.sleep(0.01)
                    continue
                close = path.startswith(b"/close") or b"close" in path
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n"
                             + (b"Connection: close\r\n" if close else b"") + b"\r\n{}")
                await writer.drain()
                if close:
                    return
        except Exception:
            pass
        finally:
            self.open_sockets -= 1
            with contextlib.suppress(Exception):
                writer.close()


# ---------------------------------------------------------------------------- helpers

def request(pool, url, timeout=TIMEOUT):
    host = url.split("/")[2].encode()
    return pool.request(b"GET", url, headers=[(b"Host", host)],
                        extensions={"timeout": timeout})


def stuck(pool):
    return [c for c in pool.connections if not c.is_idle() and not c.is_closed()]


async def assert_healthy(pool, server, label):
    # Let in-flight cleanup and server-side socket close settle.
    for _ in range(100):
        await asyncio.sleep(0.02)
        idle = sum(c.is_idle() for c in pool.connections)
        if not stuck(pool) and server.open_sockets <= idle:
            break
    assert not pool._requests, f"{label}: requests left queued: {pool._requests}"
    assert not stuck(pool), f"{label}: stuck connections {stuck(pool)} in {pool}"
    idle = sum(c.is_idle() for c in pool.connections)
    assert server.open_sockets <= idle, (
        f"{label}: server holds {server.open_sockets} open sockets, pool {idle} idle")
    # The pool must still serve a request inside a 1 s pool timeout.
    response = await asyncio.wait_for(
        request(pool, server.base + "/", {**TIMEOUT, "pool": 1.0}), 5)
    assert response.status == 200


# ---------------------------------------------------------------------------- scenarios

def test_cancel_queued_requests_before_dispatch():
    """Variant A (CONNECTING, no socket). The pool assigns a queued request a brand-new
    connection; the task is cancelled before the request ever uses it."""

    async def main():
        async with Server() as server:
            async with httpcore.AsyncConnectionPool(max_connections=1) as pool:
                for _ in range(5):
                    tasks = [asyncio.create_task(request(pool, server.base + "/"))
                             for _ in range(3)]
                    await asyncio.sleep(0)
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                await assert_healthy(pool, server, "cancel-before-dispatch")

    asyncio.run(main())


def test_cancel_after_connect_before_request_starts():
    """Variant B (NEW, open socket). The TCP connection is established, then the task is
    cancelled before HTTP/1.1 marks the connection ACTIVE (the cancellation lands on the
    connection's state lock)."""

    class CancelAfterConnect(httpcore.AsyncNetworkBackend):
        def __init__(self):
            self.inner = httpcore.AnyIOBackend()
            self.armed = True

        async def connect_tcp(self, *args, **kwargs):
            stream = await self.inner.connect_tcp(*args, **kwargs)
            if self.armed:
                asyncio.current_task().cancel()   # lands on the next checkpoint
            return stream

        async def sleep(self, seconds):
            await self.inner.sleep(seconds)

    async def main():
        async with Server() as server:
            backend = CancelAfterConnect()
            async with httpcore.AsyncConnectionPool(max_connections=2,
                                                    network_backend=backend) as pool:
                for _ in range(4):
                    task = asyncio.create_task(request(pool, server.base + "/"))
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                backend.armed = False
                await assert_healthy(pool, server, "cancel-after-connect")

    asyncio.run(main())


def _cancel_on(event_name):
    """A trace callback that cancels the running task (asyncio-natively) when httpcore
    reports `event_name`. The cancellation lands on the next await after the event."""
    async def trace(name, info):
        if name == event_name:
            asyncio.current_task().cancel()
    return trace


def test_cancel_lands_on_state_lock_after_connect_trace():
    """Variant B through the public trace hook: cancel right after connect_tcp completes."""

    async def main():
        async with Server() as server:
            async with httpcore.AsyncConnectionPool(max_connections=2) as pool:
                for _ in range(4):
                    task = asyncio.create_task(pool.request(
                        b"GET", server.base + "/", headers=[(b"Host", b"x")],
                        extensions={"timeout": TIMEOUT,
                                    "trace": _cancel_on("connection.connect_tcp.complete")}))
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                await assert_healthy(pool, server, "cancel-after-connect-trace")

    asyncio.run(main())


@pytest.mark.parametrize("path", ["/", "/close"])
def test_cancel_during_response_close(path):
    """Variant C. The response was read in full; the cancellation lands while the pool is
    closing the response (inside httpcore's anyio shield, which does not stop an
    asyncio-native Task.cancel())."""

    async def main():
        async with Server() as server:
            async with httpcore.AsyncConnectionPool(max_connections=2) as pool:
                for _ in range(4):
                    task = asyncio.create_task(pool.request(
                        b"GET", server.base + path, headers=[(b"Host", b"x")],
                        extensions={"timeout": TIMEOUT,
                                    "trace": _cancel_on("http11.response_closed.started")}))
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                await assert_healthy(pool, server, f"cancel-during-response-close {path}")

    asyncio.run(main())


def test_wait_for_timeout_while_queued_on_closing_server():
    """The production shape: callers wrap requests in asyncio.wait_for. The server closes
    each connection after answering, so every freed slot becomes a new connection for the
    next queued request, which then times out before using it."""

    async def main():
        async with Server(delay=0.1) as server:
            async with httpcore.AsyncConnectionPool(max_connections=3) as pool:
                async def call(i):
                    with contextlib.suppress(Exception, asyncio.TimeoutError):
                        r = await asyncio.wait_for(
                            request(pool, f"{server.base}/slow-close-{i}"),
                            timeout=random.choice([0.05, 0.11, 0.15, 0.25]))
                for _ in range(10):
                    await asyncio.gather(*(call(i) for i in range(12)))
                await assert_healthy(pool, server, "wait_for-closing-server")

    asyncio.run(main())


def test_random_cancellation_churn():
    """Stress (the encode/httpcore#1093 reproduction): 20 workers start requests and cancel
    them at random points against a 5-slot pool, keep-alive and close mixed."""

    async def main():
        async with Server(delay=0.01) as server:
            async with httpcore.AsyncConnectionPool(max_connections=5) as pool:
                deadline = asyncio.get_running_loop().time() + 3

                async def worker(w):
                    n = 0
                    while asyncio.get_running_loop().time() < deadline:
                        n += 1
                        path = "/slow-close" if n % 3 == 0 else "/slow"
                        task = asyncio.create_task(request(pool, server.base + path))
                        await asyncio.sleep(random.uniform(0, 0.02))
                        task.cancel()
                        with contextlib.suppress(BaseException):
                            await task

                await asyncio.gather(*(worker(w) for w in range(20)))
                await assert_healthy(pool, server, "churn")

    asyncio.run(main())


def test_cancel_while_streaming_body():
    """Cancel while a response body is being read. The half-read connection must be
    closed and removed, never returned to the pool."""

    async def main():
        async with Server() as server:
            async with httpcore.AsyncConnectionPool(max_connections=2) as pool:
                async def read_some():
                    async with pool.stream(b"GET", server.base + "/body",
                                           headers=[(b"Host", b"x")],
                                           extensions={"timeout": TIMEOUT}) as r:
                        async for _ in r.aiter_stream():
                            pass

                for _ in range(4):
                    task = asyncio.create_task(read_some())
                    await asyncio.sleep(0.1)
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                await assert_healthy(pool, server, "cancel-while-streaming")

    asyncio.run(main())


def test_httpx_client_wait_for_end_to_end():
    """Through httpx(2).AsyncClient, as an application would: a 5-connection client,
    callers time out with asyncio.wait_for, mixed keep-alive and close."""

    async def main():
        async with Server(delay=0.05) as server:
            limits = httpx.Limits(max_connections=5, max_keepalive_connections=5)
            async with httpx.AsyncClient(limits=limits,
                                         timeout=httpx.Timeout(2.0, pool=2.0)) as client:
                async def call(i):
                    path = "/slow-close" if i % 2 else "/slow"
                    with contextlib.suppress(Exception, asyncio.TimeoutError):
                        await asyncio.wait_for(client.get(server.base + path),
                                               timeout=random.uniform(0.01, 0.12))
                for _ in range(15):
                    await asyncio.gather(*(call(i) for i in range(15)))
                pool = client._transport._pool
                await assert_healthy(pool, server, "httpx-wait_for")
                r = await asyncio.wait_for(client.get(server.base + "/"), 5)
                assert r.status_code == 200

    asyncio.run(main())


def test_control_anyio_cancel_scope():
    """Control: scope-based cancellation (anyio.move_on_after) was never affected."""

    async def main():
        async with Server(delay=0.1) as server:
            async with httpcore.AsyncConnectionPool(max_connections=2) as pool:
                async def call(i):
                    with anyio.move_on_after(random.choice([0.01, 0.05, 0.15])):
                        await request(pool, f"{server.base}/slow-close-{i}")
                for _ in range(10):
                    await asyncio.gather(*(call(i) for i in range(8)))
                await assert_healthy(pool, server, "anyio-scope")

    asyncio.run(main())


def test_control_no_cancellation():
    """Control: plain traffic leaves a healthy pool."""

    async def main():
        async with Server() as server:
            async with httpcore.AsyncConnectionPool(max_connections=3) as pool:
                await asyncio.gather(*(request(pool, server.base + p)
                                       for p in ["/", "/slow", "/close"] * 10))
                await assert_healthy(pool, server, "no-cancel")

    asyncio.run(main())
