"""Closing a GreyCloud stream releases everything before returning."""

import asyncio
import gc
import json

import pytest

from greycloud import GreyCloudAsyncClient, GreyCloudCache, GreyCloudClient
from greycloud import GreyCloudConfig

from .wire import FakeCredentials, chunk, user, vertex  # noqa: F401


def cfg():
    return GreyCloudConfig(
        project_id="p", location="us", credentials_provider=FakeCredentials
    )


@pytest.fixture(autouse=True)
def _no_gc():
    """Prove the close is explicit, not a lucky garbage collection."""
    gc.disable()
    yield
    gc.enable()


@pytest.mark.parametrize("via_retry", [True, False])
@pytest.mark.parametrize("mode", [{}, {"return_chunks": True}, {"return_events": True}])
def test_async_aclose(vertex, via_retry, mode):  # noqa: F811
    async def main():
        client = GreyCloudAsyncClient(cfg(), max_concurrency=1)
        slot = client.rate_limiter._semaphore
        if via_retry:
            stream = await client.generate_with_retry(user(), streaming=True, **mode)
        else:
            stream = client.generate_content_stream(user(), **mode)
        await anext(stream)
        assert slot.locked() and not vertex.streams[0].closed
        await stream.aclose()
        # No await in between: nothing else had a chance to run.
        assert vertex.streams[0].closed
        assert not slot.locked()

    asyncio.run(main())


def test_async_cancellation_releases_everything(vertex):  # noqa: F811
    async def main():
        client = GreyCloudAsyncClient(cfg(), max_concurrency=1)
        started = asyncio.Event()

        async def consume():
            async for _ in await client.generate_with_retry(user(), streaming=True):
                started.set()
                await asyncio.sleep(60)

        stream_task = asyncio.create_task(consume())
        await started.wait()
        stream_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stream_task
        await asyncio.sleep(0.05)  # `async for` without aclose(): loop hooks run
        assert vertex.streams[0].closed
        assert not client.rate_limiter._semaphore.locked()

    asyncio.run(main())


@pytest.mark.parametrize("via_retry", [True, False])
def test_sync_close(vertex, via_retry):  # noqa: F811
    client = GreyCloudClient(cfg())
    if via_retry:
        stream = client.generate_with_retry(user(), streaming=True)
    else:
        stream = client.generate_content_stream(user())
    next(stream)
    assert not vertex.streams[0].closed
    stream.close()
    assert vertex.streams[0].closed


@pytest.mark.parametrize("bad", [{"candidates": 5}, {"error": {"code": 503}}])
def test_stream_failing_partway_is_closed(vertex, bad):  # noqa: F811
    vertex.stream_chunks = [chunk("a"), bad, chunk("c")]

    async def main():
        client = GreyCloudAsyncClient(cfg(), max_concurrency=1)
        stream = await client.generate_with_retry(user(), streaming=True)
        with pytest.raises(Exception) as held:  # keeps the traceback alive
            async for _ in stream:
                pass
        assert vertex.streams[0].closed
        assert not client.rate_limiter._semaphore.locked()
        del held

    asyncio.run(main())
    with pytest.raises(Exception):
        list(GreyCloudClient(cfg()).generate_with_retry(user(), streaming=True))
    assert vertex.streams[1].closed


def test_cache_client_stream_close(vertex):  # noqa: F811
    stream = GreyCloudCache(cfg()).generate_with_cache_stream(
        "cachedContents/1", "q", model="gemini-3.8-flash"
    )
    next(stream)
    stream.close()
    assert vertex.streams[0].closed


def test_auth_rebuild_does_not_cut_off_running_streams(
    vertex, monkeypatch  # noqa: F811
):  # noqa: F811
    """genai.Client closes its connection pool when garbage collected."""
    from google import genai

    closed = []
    real_close = genai.Client.close
    monkeypatch.setattr(
        genai.Client, "close", lambda self: (closed.append(1), real_close(self))
    )
    client = GreyCloudClient(cfg())
    stream = client.generate_with_retry(user(), streaming=True)
    assert next(stream) == "a"
    client._recreate_client(auto_reauth=False)
    assert not closed
    assert list(stream) == ["b", "c"]
    assert closed  # and the old client is released once the stream ends


def test_fake_streams_without_close_still_work():
    from greycloud._streams import aclose_stream, close_stream

    close_stream(iter(["x"]))
    asyncio.run(aclose_stream(object()))


@pytest.mark.parametrize("transport", ["httpx2", "aiohttp"])
def test_connection_is_dropped_when_aclose_returns(transport, monkeypatch):
    """Over a real loopback socket: the server sees the stream end, so Vertex
    is not left generating for a caller that has gone."""
    if transport == "aiohttp":
        pytest.importorskip("aiohttp")
    monkeypatch.setattr("google.genai._api_client.has_aiohttp", transport == "aiohttp")

    async def main():
        hung_up = asyncio.Event()

        async def serve(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            event = f"data: {json.dumps(chunk('a'))}\r\n\r\n".encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
                b"transfer-encoding: chunked\r\n\r\n"
                + f"{len(event):x}\r\n".encode()
                + event
                + b"\r\n"
            )
            await writer.drain()
            while await reader.read(65536):
                pass
            hung_up.set()
            writer.close()

        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        config = cfg()
        config.endpoint = f"http://127.0.0.1:{port}"
        client = GreyCloudAsyncClient(config, max_concurrency=1)
        stream = await client.generate_with_retry(user(), streaming=True)
        assert await anext(stream) == "a"
        await stream.aclose()
        assert not client.rate_limiter._semaphore.locked()
        await asyncio.wait_for(hung_up.wait(), 2)
        await client.client.aio.aclose()
        server.close()

    asyncio.run(main())
