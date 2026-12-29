"""Transport-level fake of Vertex AI: the real SDK runs, no socket is opened."""

import json
from typing import Any, List

import httpx2
import pytest
from google.auth import credentials as ga_credentials
from google.genai import types

USAGE = {
    "promptTokenCount": 11,
    "cachedContentTokenCount": 7,
    "candidatesTokenCount": 5,
    "thoughtsTokenCount": 3,
    "totalTokenCount": 19,
}


def chunk(text="ok", thought=False, **extra):
    part = {"text": text, **({"thought": True} if thought else {})}
    return {"candidates": [{"content": {"role": "model", "parts": [part]}}], **extra}


def user(text="hi"):
    return [types.Content(role="user", parts=[types.Part.from_text(text=text)])]


class TrackedStream(httpx2.SyncByteStream, httpx2.AsyncByteStream):
    """SSE body that records when the HTTP response is closed."""

    def __init__(self, chunks):
        self._chunks = [f"data: {json.dumps(c)}\r\n\r\n".encode() for c in chunks]
        self.closed = False

    def __iter__(self):
        # Like httpcore2's stream: abandoning the iteration closes it.
        try:
            yield from self._chunks
        except GeneratorExit:
            self.close()
            raise

    async def __aiter__(self):
        for c in self._chunks:
            yield c

    def close(self):
        self.closed = True

    async def aclose(self):
        self.closed = True


class FakeVertex:
    def __init__(self):
        self.requests: List[httpx2.Request] = []
        self.streams: List[TrackedStream] = []
        self.stream_chunks: List[Any] = [chunk("a"), chunk("b"), chunk("c")]
        # Replies used up first, one per request: an int status, an exception
        # to raise, or a callable taking the request.
        self.script: List[Any] = []

    @property
    def bodies(self):
        return [json.loads(r.content) for r in self.requests]

    @property
    def urls(self):
        return [str(r.url) for r in self.requests]

    @property
    def tokens(self):
        return [
            r.headers["authorization"].removeprefix("Bearer ") for r in self.requests
        ]

    def reply(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, BaseException):
                raise step
            if isinstance(step, int):
                return httpx2.Response(
                    step, json={"error": {"code": step, "message": "x", "status": "X"}}
                )
            return step(request)
        if ":streamGenerateContent" in str(request.url):
            stream = TrackedStream(self.stream_chunks)
            self.streams.append(stream)
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, stream=stream
            )
        if ":countTokens" in str(request.url):
            return httpx2.Response(200, json={"totalTokens": 42})
        return httpx2.Response(200, json=chunk("ok", usageMetadata=USAGE))


@pytest.fixture
def vertex(monkeypatch):
    fake = FakeVertex()

    def handle(self, request):
        request.read()
        return fake.reply(request)

    async def ahandle(self, request):
        await request.aread()
        return fake.reply(request)

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", ahandle)
    # aiohttp, when installed, would take over the SDK's async requests.
    monkeypatch.setattr("google.genai._api_client.has_aiohttp", False)
    return fake


class FakeCredentials(ga_credentials.Credentials):
    """Mints ``<name>-1``, ``<name>-2``, ... or fails to refresh."""

    def __init__(self, name="tok", refresh_error=None):
        super().__init__()
        self.name = name
        self.refresh_error = refresh_error
        self.refreshes = 0

    def refresh(self, request):
        self.refreshes += 1
        if self.refresh_error is not None:
            raise self.refresh_error
        self.token = f"{self.name}-{self.refreshes}"


async def collect(agen) -> list:
    return [item async for item in agen]
