"""Every README Python block and every example runs, offline."""

import asyncio
import re
import runpy
from pathlib import Path
from unittest.mock import MagicMock

import httpx2
import pytest
import requests

from .wire import FakeCredentials, chunk, user, vertex  # noqa: F401

ROOT = Path(__file__).parent.parent
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
CACHE = {
    "name": "projects/p/locations/global/cachedContents/1",
    "displayName": "my-document-cache",
    "usageMetadata": {"totalTokenCount": 2048},
}
JOB = {
    "name": "projects/p/locations/global/batchPredictionJobs/1",
    "state": "JOB_STATE_SUCCEEDED",
    "outputConfig": {"gcsDestination": {"outputUriPrefix": "gs://b/results/x"}},
    "outputInfo": {"gcsOutputDirectory": "gs://b/results/x"},
}


@pytest.fixture
def google(vertex, monkeypatch, tmp_path):  # noqa: F811
    """Fake Vertex AI, Discovery Engine and Cloud Storage."""
    generate = vertex.reply

    def reply(request):
        url = str(request.url)
        for marker, one in (("cachedContents", CACHE), ("batchPrediction", JOB)):
            if marker in url and "generateContent" not in url:
                vertex.requests.append(request)
                if request.method == "DELETE":
                    return httpx2.Response(200, json={})
                listing = request.method == "GET" and url.split("?")[0].endswith(marker)
                return httpx2.Response(200, json={marker: [one]} if listing else one)
        return generate(request)

    monkeypatch.setattr(vertex, "reply", reply)
    monkeypatch.setattr("greycloud.auth.get_credentials", lambda **k: FakeCredentials())
    monkeypatch.setattr(
        "greycloud.grounding.get_credentials", lambda **k: FakeCredentials()
    )

    def search(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"results": []}'
        return response

    monkeypatch.setattr("greycloud.grounding.requests.post", search)
    storage = MagicMock()
    blob = storage.Client.return_value.bucket.return_value.blob.return_value
    blob.name = "results/x/predictions.jsonl"
    storage.Client.return_value.list_blobs.return_value = [blob]
    storage.Client.return_value.bucket.return_value.list_blobs.return_value = [blob]
    monkeypatch.setattr("greycloud.batch.storage", storage)
    monkeypatch.setattr("greycloud.batch.GCS_AVAILABLE", True)
    monkeypatch.setattr("greycloud.batch.time.sleep", lambda s: None)
    monkeypatch.setenv("PROJECT_ID", "p")
    monkeypatch.chdir(tmp_path)
    vertex.stream_chunks = [chunk("x" * 300) for _ in range(4)]
    return vertex


@pytest.fixture
def key_file(monkeypatch):
    """Service account key loading without a key."""
    loaded = []

    def load(path, **kwargs):
        loaded.append(path)
        return FakeCredentials("sa")

    monkeypatch.setattr(
        "google.oauth2.service_account.Credentials.from_service_account_file", load
    )
    monkeypatch.setenv("KEY_FILE", "/run/secrets/sa.json")
    return loaded


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(google, key_file, capsys, path):
    runpy.run_path(str(path), run_name="__main__")
    out = capsys.readouterr().out
    assert google.requests
    assert "Error" not in out
    if path.stem == "own_credentials":
        assert key_file and set(google.tokens) == {"sa-1"}
        assert google.urls[0].startswith("https://aiplatform.us.rep.googleapis.com/")
        assert google.streams[0].closed
        assert out.count("x" * 300) == 2  # stopped early


def test_readme_python_blocks_run_in_order(google, key_file):
    text = (ROOT / "README.md").read_text()
    blocks = [
        (text[: m.start()].count("\n") + 2, m.group(1))
        for m in re.finditer(r"^```python\n(.*?)^```", text, re.S | re.M)
    ]
    assert len(blocks) > 15
    names = {"__name__": "readme"}
    for line, source in blocks:
        sent = len(google.requests)
        try:
            exec(compile("\n" * (line - 1) + source, "README.md", "exec"), names)
        except Exception as e:
            pytest.fail(f"README.md block at line {line}: {type(e).__name__}: {e}")
        if "print(response.text)" in source:
            assert len(google.requests) > sent, f"README.md block at line {line}"

    assert asyncio.run(names["first_chunk"](user())) == "x" * 300
    assert google.streams[-1].closed


def test_readme_links_and_paths_resolve():
    text = (ROOT / "README.md").read_text()
    slugs = {
        re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")
        for h in re.findall(r"^#+ (.+)$", text, re.M)
    }
    for anchor in re.findall(r"\]\(#([^)]+)\)", text):
        assert anchor in slugs, anchor
    mentioned = set(re.findall(r"`(examples/\w+\.py)`", text))
    assert mentioned == {f"examples/{p.name}" for p in EXAMPLES}
