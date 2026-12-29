"""google-genai 3.x behavior checked on the final HTTP request.

The real SDK runs against a fake transport (tests/wire.py) or a loopback
server, so these cover the URL, body, retries and exceptions it produces.
"""

import asyncio
import socket
import threading

import httpx2
import pytest
import requests
from google.auth import exceptions as ga_exceptions
from google.genai import errors, types

from greycloud import GreyCloudAsyncClient, GreyCloudClient, GreyCloudConfig
from greycloud.errors import is_retryable_error

from .wire import FakeCredentials, chunk, collect, user, vertex, USAGE  # noqa: F401

US = "https://aiplatform.us.rep.googleapis.com/"


def cfg(**kw):
    kw.setdefault("project_id", "p")
    kw.setdefault("location", "us")
    kw.setdefault("credentials_provider", FakeCredentials)
    return GreyCloudConfig(**kw)


CALL_OPTIONS = [
    {},
    {"http_options": types.HttpOptions(extra_body={"x": 1})},
    {"http_options": {"headers": {"x-a": "b"}}, "request_timeout": 5},
]


class TestLocationStaysInTheUS:
    @pytest.mark.parametrize("endpoint", [None, "https://aiplatform.googleapis.com/"])
    @pytest.mark.parametrize("opts", CALL_OPTIONS)
    def test_sync(self, vertex, opts, endpoint):  # noqa: F811
        client = GreyCloudClient(cfg(**({"endpoint": endpoint} if endpoint else {})))
        client.generate_content(user(), **opts)
        client.generate_with_retry(user(), max_retries=0, **opts)
        list(client.generate_content_stream(user(), **opts))
        list(client.generate_with_retry(user(), streaming=True, **opts))
        assert client.count_tokens(user()) == 42
        assert len(vertex.urls) == 5
        assert all(u.startswith(US) and "/locations/us/" in u for u in vertex.urls)

    @pytest.mark.parametrize("opts", CALL_OPTIONS)
    def test_async(self, vertex, opts):  # noqa: F811
        async def main():
            client = GreyCloudAsyncClient(cfg())
            await client.generate_content(user(), **opts)
            await client.generate_with_retry(user(), max_retries=0, **opts)
            await collect(client.generate_content_stream(user(), **opts))
            await collect(
                await client.generate_with_retry(user(), streaming=True, **opts)
            )
            assert await client.count_tokens(user()) == 42

        asyncio.run(main())
        assert len(vertex.urls) == 5
        assert all(u.startswith(US) and "/locations/us/" in u for u in vertex.urls)

    def test_after_auth_rebuild(self, vertex, monkeypatch):  # noqa: F811
        monkeypatch.setattr("greycloud.client.time.sleep", lambda s: None)

        async def no_sleep(s):
            pass

        client = GreyCloudClient(cfg())
        first = client.client
        vertex.script = [401]
        assert client.generate_with_retry(user(), **CALL_OPTIONS[2]).text == "ok"
        assert client.client is not first
        client.count_tokens(user())

        async def main():
            aclient = GreyCloudAsyncClient(cfg())
            afirst = aclient.client
            vertex.script = [401]
            stream = await aclient.generate_with_retry(user(), streaming=True)
            assert await collect(stream) == ["a", "b", "c"]
            assert aclient.client is not afirst
            await aclient.count_tokens(user())

        monkeypatch.setattr("greycloud.async_client.asyncio.sleep", no_sleep)
        asyncio.run(main())
        assert len(vertex.urls) == 6
        assert all(u.startswith(US) and "/locations/us/" in u for u in vertex.urls)


class TestStreamingModes:
    def test_raw_chunks_keep_usage(self, vertex):  # noqa: F811
        vertex.stream_chunks = [
            chunk("hm", thought=True),
            chunk("a"),
            chunk("b", usageMetadata=USAGE),
        ]
        thoughts = []
        client = GreyCloudClient(cfg())

        async def main():
            aclient = GreyCloudAsyncClient(cfg())
            return await collect(
                await aclient.generate_with_retry(
                    user(),
                    streaming=True,
                    return_chunks=True,
                    on_thought=thoughts.append,
                )
            )

        sync_chunks = list(
            client.generate_with_retry(
                user(), streaming=True, return_chunks=True, on_thought=thoughts.append
            )
        )
        for chunks in (sync_chunks, asyncio.run(main())):
            usage = chunks[-1].usage_metadata
            assert (
                usage.prompt_token_count,
                usage.cached_content_token_count,
                usage.candidates_token_count,
                usage.thoughts_token_count,
                usage.total_token_count,
            ) == (11, 7, 5, 3, 19)
        assert thoughts == ["hm", "hm"]
        assert list(client.generate_content_stream(user(), return_events=True)) == [
            {"thought": "hm"},
            {"text": "a"},
            {"text": "b"},
        ]

    def test_continuation_is_one_request_unless_opted_in(self, vertex):  # noqa: F811
        def cut_off(request):
            body = chunk("part1 ", usageMetadata=USAGE)
            body["candidates"][0].update(
                finishReason="CONTINUATION", continuationToken="dG9r"
            )
            return httpx2.Response(200, json=body)

        client = GreyCloudClient(cfg())
        vertex.script = [cut_off]
        client.generate_content(user())
        assert len(vertex.requests) == 1
        vertex.script = [cut_off]
        merged = client.generate_content(user(), automatic_continuation=True)
        assert len(vertex.requests) == 3
        assert merged.text == "part1 ok"

    def test_per_call_model_and_thinking_config(self, vertex):  # noqa: F811
        GreyCloudClient(cfg()).generate_content(
            user(),
            model="gemini-4-carbon",
            thinking_config=types.ThinkingConfig(
                thinking_level="LOW", include_thoughts=False
            ),
        )
        assert "/models/gemini-4-carbon:" in vertex.urls[0]
        assert vertex.bodies[0]["generationConfig"]["thinkingConfig"] == {
            "thinking_level": "LOW",
            "include_thoughts": False,
        }


class TestAttempts:
    @pytest.mark.parametrize("status", [429, 500, 503, 529])
    def test_max_retries_zero_is_one_request(self, vertex, status):  # noqa: F811
        client = GreyCloudClient(cfg())
        vertex.script = [status] * 9
        with pytest.raises(Exception):
            client.generate_with_retry(user(), max_retries=0)
        assert len(vertex.requests) == 1

        async def main():
            aclient = GreyCloudAsyncClient(cfg())
            with pytest.raises(Exception):
                await aclient.generate_with_retry(user(), max_retries=0)
            with pytest.raises(Exception):
                await collect(
                    await aclient.generate_with_retry(
                        user(), max_retries=0, streaming=True
                    )
                )

        asyncio.run(main())
        assert len(vertex.requests) == 3

    def test_read_timeout_is_not_rerun(self, vertex):  # noqa: F811
        client = GreyCloudClient(cfg())
        vertex.script = [httpx2.ReadTimeout("slow")]
        with pytest.raises(httpx2.ReadTimeout):
            client.generate_with_retry(user())
        assert len(vertex.requests) == 1

    def test_server_side_timeout_is_not_rerun(self, vertex):  # noqa: F811
        """The SDK sends request_timeout to the server as its deadline."""
        client = GreyCloudClient(cfg())
        vertex.script = [504]
        with pytest.raises(Exception):
            client.generate_with_retry(user(), request_timeout=5)
        assert len(vertex.requests) == 1
        assert vertex.requests[0].headers["x-server-timeout"] == "5"

    @pytest.mark.parametrize(
        "handled",
        [
            errors.ServerError(503, {"error": {"code": 503}}),
            errors.ClientError(401, {"error": {"code": 401}}),
            ga_exceptions.RefreshError("expired token"),
        ],
    )
    def test_timeout_inside_an_except_block(self, vertex, handled):  # noqa: F811
        """Python links the handled error to the timeout; it must not decide."""
        client = GreyCloudClient(cfg())

        async def afallback():
            await GreyCloudAsyncClient(cfg()).generate_with_retry(user())

        for run in (
            lambda: client.generate_with_retry(user()),
            lambda: list(client.generate_with_retry(user(), streaming=True)),
            lambda: asyncio.run(afallback()),
        ):
            vertex.requests.clear()
            vertex.script = [httpx2.ReadTimeout("slow")]
            try:
                raise handled
            except Exception:
                with pytest.raises(httpx2.ReadTimeout):
                    run()
            assert len(vertex.requests) == 1


class LoopbackServer:
    """Accepts connections; either never answers or drops them after reading."""

    def __init__(self, drop):
        self.requests = 0
        self.drop = drop
        self._open = []
        self._sock = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._sock.getsockname()[1]}"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            conn.recv(65536)
            self.requests += 1
            conn.close() if self.drop else self._open.append(conn)

    def close(self):
        for s in [*self._open, self._sock]:
            s.close()


@pytest.fixture(params=["httpx2", "aiohttp"])
def transport(request, monkeypatch):
    if request.param == "aiohttp":
        pytest.importorskip("aiohttp")
    monkeypatch.setattr(
        "google.genai._api_client.has_aiohttp", request.param == "aiohttp"
    )
    return request.param


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("drop", [False, True])
def test_real_transport_failure_sends_one_request(transport, drop, streaming):
    """A timed-out generation is never re-run, and with max_retries=0 neither
    is a dropped one, although the SDK re-sends dropped aiohttp requests."""
    server = LoopbackServer(drop)

    async def main():
        client = GreyCloudAsyncClient(cfg(endpoint=server.url))
        with pytest.raises(Exception) as caught:
            result = await client.generate_with_retry(
                user(),
                max_retries=0 if drop else 5,
                streaming=streaming,
                request_timeout=1,
            )
            await collect(result)
        assert is_retryable_error(caught.value) is drop
        await client.client.aio.aclose()

    try:
        asyncio.run(main())
        assert server.requests == 1
    finally:
        server.close()


class TestTimeoutClassification:
    """Timeouts after the request was sent are final; before it, retryable."""

    @pytest.mark.parametrize(
        "error",
        [
            httpx2.ReadTimeout("x"),
            httpx2.WriteTimeout("x"),
            httpx2.PoolTimeout("x"),
            requests.exceptions.ReadTimeout("x"),
            ga_exceptions.TimeoutError("x"),
            asyncio.TimeoutError(),
        ],
    )
    def test_final(self, error):
        assert is_retryable_error(error) is False
        wrapped = RuntimeError("wrapped")
        wrapped.__cause__ = error
        assert is_retryable_error(wrapped) is False

    @pytest.mark.parametrize(
        "error",
        [
            httpx2.ConnectTimeout("x"),
            httpx2.ConnectError("x"),
            requests.exceptions.ConnectTimeout("x"),
        ],
    )
    def test_retryable(self, error):
        assert is_retryable_error(error) is True

    def test_aiohttp(self):
        aiohttp = pytest.importorskip("aiohttp")
        assert is_retryable_error(aiohttp.SocketTimeoutError("x")) is False
        assert is_retryable_error(aiohttp.ServerTimeoutError("x")) is False
        assert is_retryable_error(aiohttp.ConnectionTimeoutError("x")) is True
        assert is_retryable_error(aiohttp.ServerDisconnectedError()) is True


class TestExtraBody:
    def test_reaches_the_wire_together_with_request_timeout(self, vertex):  # noqa: F811
        client = GreyCloudClient(cfg())
        for opts in (
            types.HttpOptions(extra_body={"custom": {"a": 1}}),
            {"extra_body": {"custom": {"a": 1}}},
        ):
            client.generate_content(user(), http_options=opts, request_timeout=7)
        for request, body in zip(vertex.requests, vertex.bodies):
            assert body["custom"] == {"a": 1}
            assert request.extensions["timeout"]["read"] == 7


@pytest.mark.parametrize("model", ["gemini-4-hydrogen", "gemini-4-neon"])
def test_xhigh_only_where_documented(vertex, model):  # noqa: F811
    client = GreyCloudClient(cfg())
    client.generate_content(user(), model=model, thinking_level="XHIGH")
    config = vertex.bodies[0]["generationConfig"]
    assert config["thinkingConfig"]["thinking_level"] == "XHIGH"
    for other in ("gemini-4-argon", "gemini-4-carbon"):
        with pytest.raises(ValueError, match="XHIGH"):
            client.generate_content(user(), model=other, thinking_level="XHIGH")


def test_outside_network_and_gcloud_are_blocked():
    import subprocess

    from .conftest import BlockedInTests

    with pytest.raises(BlockedInTests):
        socket.create_connection(("aiplatform.googleapis.com", 443), timeout=1)
    with pytest.raises(BlockedInTests):
        socket.create_connection(("192.0.2.1", 443), timeout=1)
    with pytest.raises(BlockedInTests):
        subprocess.run(["gcloud", "--version"])
