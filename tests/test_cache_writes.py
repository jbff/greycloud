"""disable_cache_writes: accepted now, honored once SDK and model allow it."""

import asyncio
import logging

import pytest
from google.genai import models as genai_models
from google.genai import types

from greycloud import GreyCloudAsyncClient, GreyCloudClient, GreyCloudConfig
from greycloud import cache_control as cc

from .wire import FakeCredentials, collect, user, vertex  # noqa: F401

HYDROGEN = "gemini-4-hydrogen"


def cfg(**kw):
    return GreyCloudConfig(
        project_id="p", location="us", credentials_provider=FakeCredentials, **kw
    )


@pytest.fixture(autouse=True)
def _fresh_state():
    cc._warned.clear()
    cc._sdk_sends_cache_control_on_vertex.cache_clear()
    yield
    cc._warned.clear()
    cc._sdk_sends_cache_control_on_vertex.cache_clear()


@pytest.fixture
def future_sdk(monkeypatch):
    """An SDK whose Vertex converter sends cache_control instead of raising.

    The wire format here is made up; GreyCloud must pass on whatever it is.
    """
    real = genai_models._GenerateContentConfig_to_vertex

    def convert(api_client, from_object, parent_object=None, *args, **kwargs):
        plain = from_object
        value = None
        if isinstance(from_object, types.GenerateContentConfig):
            value = from_object.cache_control
            plain = from_object.model_copy(update={"cache_control": None})
        elif from_object.get("cache_control"):
            plain = dict(from_object)
            value = plain.pop("cache_control")
        out = real(api_client, plain, parent_object, *args, **kwargs)
        if value is not None:
            parent_object["futureCacheField"] = "OFF"
        return out

    monkeypatch.setattr(genai_models, "_GenerateContentConfig_to_vertex", convert)


def call_all_ways(**opts):
    client = GreyCloudClient(cfg())
    client.generate_content(user(), **opts)
    client.generate_with_retry(user(), **opts)
    list(client.generate_content_stream(user(), **opts))
    list(client.generate_with_retry(user(), streaming=True, **opts))

    async def main():
        aclient = GreyCloudAsyncClient(cfg())
        await aclient.generate_content(user(), **opts)
        await aclient.generate_with_retry(user(), **opts)
        await collect(aclient.generate_content_stream(user(), **opts))
        await collect(await aclient.generate_with_retry(user(), streaming=True, **opts))

    asyncio.run(main())


def test_unsupported_today_sends_the_plain_request_and_warns_once(
    vertex, caplog  # noqa: F811
):
    call_all_ways(model=HYDROGEN)
    plain = vertex.bodies[:]
    assert not caplog.records
    vertex.requests.clear()
    call_all_ways(model=HYDROGEN, disable_cache_writes=True)
    assert vertex.bodies == plain
    warnings = [r for r in caplog.records if "disable_cache_writes" in r.message]
    assert len(warnings) == 1
    assert "may be billed" in warnings[0].message
    assert cc.cache_write_opt_out_supported(HYDROGEN) is False


def test_takes_effect_when_the_sdk_supports_it(
    vertex, future_sdk, caplog  # noqa: F811
):
    call_all_ways(model=HYDROGEN, disable_cache_writes=True)
    assert len(vertex.bodies) == 8
    assert all(b["futureCacheField"] == "OFF" for b in vertex.bodies)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert cc.cache_write_opt_out_supported(HYDROGEN) is True
    vertex.requests.clear()
    call_all_ways(model=HYDROGEN)
    assert not any("futureCacheField" in b for b in vertex.bodies)


def test_older_models_never_get_the_field(vertex, future_sdk, caplog):  # noqa: F811
    GreyCloudClient(cfg()).generate_content(
        user(), model="gemini-4-argon", disable_cache_writes=True
    )
    assert "futureCacheField" not in vertex.bodies[0]
    assert "gemini-4-argon" in caplog.text


@pytest.mark.parametrize(
    "model, expected",
    [
        ("gemini-4-hydrogen", True),
        ("gemini-4-neon", True),
        ("gemini-helium", True),
        ("publishers/google/models/gemini-5-x", True),
        ("gemini-4-argon", False),
        ("gemini-4-carbon-cyber", False),
        ("gemini-3.8-flash", False),
        ("gemini-flash-latest", False),
        ("projects/p/locations/us/endpoints/123", False),
        ("", False),
    ],
)
def test_model_gate(model, expected):
    assert cc._model_accepts_cache_control(model) is expected


@pytest.mark.parametrize("is_async", [False, True])
def test_decided_before_the_grounding_search(
    vertex, monkeypatch, is_async  # noqa: F811
):  # noqa: F811
    order = []
    monkeypatch.setattr(
        "greycloud.generation_config.resolve_cache_write_opt_out",
        lambda flag, model: order.append("decided"),
    )

    async def asearch(*a, **k):
        order.append("searched")
        return []

    monkeypatch.setattr(
        "greycloud.client.search_sources", lambda *a, **k: order.append("searched")
    )
    monkeypatch.setattr("greycloud.async_client.asearch_sources", asearch)
    config = cfg(use_vertex_ai_search=True, vertex_ai_search_datastore="d")
    if is_async:

        async def main():
            await GreyCloudAsyncClient(config).generate_content(
                user(), disable_cache_writes=True
            )

        asyncio.run(main())
    else:
        GreyCloudClient(config).generate_content(user(), disable_cache_writes=True)
    assert order == ["decided", "searched"]


def test_none_means_not_set(vertex, caplog):  # noqa: F811
    GreyCloudClient(cfg()).generate_content(user(), disable_cache_writes=None)
    assert len(vertex.requests) == 1 and not caplog.records


def test_bad_values_fail_on_the_call(vertex):  # noqa: F811
    client = GreyCloudClient(cfg())
    with pytest.raises(TypeError, match="disable_cache_writes"):
        client.generate_with_retry(user(), streaming=True, disable_cache_writes="no")
    with pytest.raises(ValueError, match="not both"):
        client.generate_content(
            user(), disable_cache_writes=True, cache_control={"mode": "OFF"}
        )
    assert not vertex.requests


def test_extra_body_still_works_with_the_option(vertex):  # noqa: F811
    GreyCloudClient(cfg()).generate_content(
        user(),
        model=HYDROGEN,
        disable_cache_writes=True,
        request_timeout=9,
        http_options={"extra_body": {"manual": True}},
    )
    assert vertex.bodies[0]["manual"] is True
    assert vertex.requests[0].extensions["timeout"]["read"] == 9


def test_batch_drops_cache_control(caplog):
    from greycloud import GreyCloudBatch

    line = GreyCloudBatch(cfg())._serialize_batch_request(
        types.InlinedRequest(
            contents=user(),
            config=types.GenerateContentConfig(cache_control={"mode": "OFF"}),
        ),
        HYDROGEN,
    )
    assert "acheControl" not in str(line)
    assert "cache writes may be billed" in caplog.text
