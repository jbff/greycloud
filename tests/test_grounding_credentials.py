"""Grounding credential reuse and event-loop safety (0.6.0)."""

import asyncio
import threading
import time
from unittest.mock import MagicMock, patch

from greycloud import grounding
from greycloud.config import GreyCloudConfig


def _cfg(**kw):
    kw.setdefault("project_id", "p")
    return GreyCloudConfig(**kw)


def _creds():
    c = MagicMock()
    c.token = None
    c.expired = True

    def refresh(req):
        c.token = "tok"
        c.expired = False

    c.refresh.side_effect = refresh
    return c


def test_credentials_resolved_and_refreshed_once_per_config():
    creds = _creds()
    with patch.object(grounding, "get_credentials", return_value=creds) as gc:
        for _ in range(3):
            headers, err = grounding._build_headers(_cfg(sa_email="sa@p.iam"))
            assert err is None
            assert headers["Authorization"] == "Bearer tok"
    assert gc.call_count == 1
    assert creds.refresh.call_count == 1


def test_failed_refresh_evicts_cache():
    bad = MagicMock(token=None, expired=True)
    bad.refresh.side_effect = RuntimeError("iam down")
    good = _creds()
    with patch.object(grounding, "get_credentials", side_effect=[bad, good]):
        _, err = grounding._build_headers(_cfg())
        assert "iam down" in err
        headers, err = grounding._build_headers(_cfg())
    assert err is None and headers["Authorization"] == "Bearer tok"


def test_distinct_identities_not_shared():
    with patch.object(
        grounding, "get_credentials", side_effect=[_creds(), _creds()]
    ) as gc:
        grounding._build_headers(_cfg(sa_email="a@p.iam"))
        grounding._build_headers(_cfg(sa_email="b@p.iam"))
    assert gc.call_count == 2


def test_async_search_builds_headers_off_the_event_loop():
    loop_thread = []
    header_thread = []

    def slow_headers(config):
        header_thread.append(threading.get_ident())
        time.sleep(0.05)
        return None, "no creds"  # search degrades to []

    async def main():
        loop_thread.append(threading.get_ident())
        ticks = 0

        async def ticker():
            nonlocal ticks
            for _ in range(10):
                await asyncio.sleep(0.005)
                ticks += 1

        t = asyncio.create_task(ticker())
        cfg = _cfg(
            use_vertex_ai_search=True,
            vertex_ai_search_datastore="projects/p/locations/global/collections/default_collection/dataStores/d",
        )
        result = await grounding.asearch_sources(cfg, "what is the policy")
        await t
        return result, ticks

    with patch.object(grounding, "_build_headers", side_effect=slow_headers):
        result, ticks = asyncio.run(main())
    assert result == []
    assert header_thread and header_thread[0] != loop_thread[0]
    assert ticks == 10
