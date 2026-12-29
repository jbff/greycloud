"""Regression tests for the 0.6.0 hardening pass (code-review findings).

Covers: gcloud-fallback credentials through the real SDK request path,
token refresh, error classification (retry / auth), sync re-login pickup,
automatic-continuation default, streaming concurrency, count_tokens
fallback robustness and the default location.
"""

import asyncio
import datetime
import json
import logging
import subprocess
from unittest.mock import MagicMock, patch

import google.auth
import httpx2 as httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import models as genai_models
from google.genai import types

from greycloud import auth as gauth
from greycloud.async_client import GreyCloudAsyncClient
from greycloud.client import GreyCloudClient
from greycloud.config import GreyCloudConfig, content_text_chars
from greycloud.errors import is_auth_error, is_retryable_error, status_code
from greycloud.rate_limiter import VertexRateLimiter


def _cfg(**kw):
    kw.setdefault("project_id", "p")
    kw.setdefault("location", "us-east4")
    return GreyCloudConfig(**kw)


def _api_error(code, status="ERR", message="boom"):
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, {"error": {"code": code, "status": status, "message": message}})


def _user(text="hi"):
    return [types.Content(role="user", parts=[types.Part.from_text(text=text)])]


# ---------------------------------------------------------------------------
# gcloud fallback credentials (F1, F13)
# ---------------------------------------------------------------------------


def _gcloud_fallback_client(token="ya29.first"):
    with (
        patch.object(google.auth, "default", side_effect=Exception("no ADC")),
        patch.object(gauth.subprocess, "check_output", return_value=token + "\n"),
    ):
        return gauth.create_client(project_id="proj-x", location="us-east4")


class TestGcloudFallbackCredentials:
    def test_request_reaches_transport_through_real_sdk(self):
        """The SDK reads credentials.quota_project_id etc. on every request;
        the fallback credentials must survive that and send the token."""
        client = _gcloud_fallback_client()
        sent = []

        def fake_send(self, request, *a, **k):
            sent.append(request)
            body = {
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "ok"}]}}
                ]
            }
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "application/json"},
                content=json.dumps(body).encode(),
            )

        with patch.object(httpx.Client, "send", fake_send):
            resp = client.models.generate_content(
                model="gemini-4-carbon", contents="hi"
            )

        assert resp.text == "ok"
        assert len(sent) == 1
        assert sent[0].headers["authorization"] == "Bearer ya29.first"

    def test_credentials_have_real_expiry_and_refresh_via_gcloud(self):
        with patch.object(
            gauth.subprocess, "check_output", return_value="ya29.new\n"
        ) as co:
            creds = gauth.GcloudTokenCredentials("ya29.old", sa_email="sa@p.iam")
            assert creds.token == "ya29.old"
            assert creds.quota_project_id is None
            assert creds.valid and not creds.expired
            # Simulate the token lapsing.
            creds.expiry = datetime.datetime(2000, 1, 1)
            assert creds.expired
            creds.refresh(None)
        assert creds.token == "ya29.new"
        assert not creds.expired
        cmd = co.call_args[0][0]
        assert cmd[:3] == ["gcloud", "auth", "print-access-token"]
        assert "--impersonate-service-account" in cmd and "sa@p.iam" in cmd

    def test_refresh_failure_raises_refresh_error(self):
        from google.auth.exceptions import RefreshError

        creds = gauth.GcloudTokenCredentials("tok")
        with patch.object(
            gauth.subprocess,
            "check_output",
            side_effect=subprocess.CalledProcessError(1, "gcloud"),
        ):
            with pytest.raises(RefreshError):
                creds.refresh(None)

    def test_sa_not_found_fallback_refreshes_without_impersonation(self):
        calls = []

        def fake_check_output(cmd, **kw):
            calls.append(cmd)
            if "--impersonate-service-account" in cmd:
                raise subprocess.CalledProcessError(
                    1, cmd, stderr="ERROR: gaia id not found"
                )
            return "ya29.user\n"

        with (
            patch.object(google.auth, "default", side_effect=Exception("no ADC")),
            patch.object(
                gauth.subprocess, "check_output", side_effect=fake_check_output
            ),
        ):
            creds = gauth.get_credentials("p", sa_email="ghost@p.iam")
            creds.refresh(None)
        assert creds.token == "ya29.user"
        assert "--impersonate-service-account" not in calls[-1]


# ---------------------------------------------------------------------------
# Error classification (F5, F9)
# ---------------------------------------------------------------------------


class TestErrorClassification:
    @pytest.mark.parametrize("code", [408, 429, 500, 502, 503, 529])
    def test_retryable_statuses(self, code):
        assert is_retryable_error(_api_error(code)) is True

    @pytest.mark.parametrize("code", [400, 403, 404, 409, 422, 504])
    def test_non_retryable_statuses(self, code):
        assert is_retryable_error(_api_error(code)) is False

    def test_deterministic_python_errors_not_retryable(self):
        for err in (
            ValueError("x"),
            TypeError("x"),
            AttributeError("x"),
            KeyError("x"),
        ):
            assert is_retryable_error(err) is False

    def test_timeouts_not_retryable_but_connect_errors_are(self):
        req = httpx.Request("POST", "https://x")
        assert is_retryable_error(httpx.ReadTimeout("slow", request=req)) is False
        assert is_retryable_error(TimeoutError()) is False
        assert is_retryable_error(httpx.ConnectTimeout("c", request=req)) is True
        assert is_retryable_error(httpx.ConnectError("c", request=req)) is True
        assert is_retryable_error(ConnectionResetError()) is True

    def test_status_from_chain(self):
        wrapped = RuntimeError("wrapper")
        wrapped.__cause__ = _api_error(503)
        assert status_code(wrapped) == 503
        assert is_retryable_error(wrapped) is True

    def test_auth_classification_uses_status(self):
        assert is_auth_error(_api_error(401, "UNAUTHENTICATED")) is True
        assert is_auth_error(_api_error(403, "PERMISSION_DENIED")) is False
        # Substring false positives of the pre-0.6.0 matcher:
        assert (
            is_auth_error(_api_error(504, "DEADLINE_EXCEEDED", "Deadline expired"))
            is False
        )
        assert (
            is_auth_error(_api_error(404, "NOT_FOUND", "projects/acme-403-prod"))
            is False
        )
        assert (
            is_auth_error(
                AttributeError("'Creds' object has no attribute '_quota_project_id'")
            )
            is False
        )

    def test_google_auth_errors_are_auth(self):
        from google.auth.exceptions import DefaultCredentialsError, RefreshError

        assert is_auth_error(RefreshError("Reauthentication is needed")) is True
        assert is_auth_error(DefaultCredentialsError("none")) is True
        assert (
            is_auth_error(RuntimeError("Failed to acquire OAuth credentials.")) is True
        )


# ---------------------------------------------------------------------------
# Retry loops (F5, F9, F10)
# ---------------------------------------------------------------------------


@pytest.fixture
def no_sleep():
    with patch("greycloud.client.time.sleep") as s:
        yield s


class TestSyncRetry:
    def _client(self, cfg=None):
        with patch("greycloud.client.create_client", return_value=MagicMock()):
            return GreyCloudClient(cfg or _cfg())

    @pytest.mark.parametrize("code", [400, 403, 404])
    def test_client_errors_fail_fast(self, no_sleep, code):
        gc = self._client()
        gc._client.models.generate_content.side_effect = _api_error(code)
        with patch.object(gc, "_recreate_client") as rec:
            with pytest.raises(genai_errors.ClientError):
                gc.generate_with_retry(_user(), max_retries=5)
        assert gc._client.models.generate_content.call_count == 1
        rec.assert_not_called()
        no_sleep.assert_not_called()

    def test_stream_client_errors_fail_fast(self, no_sleep):
        gc = self._client()
        gc._client.models.generate_content_stream.side_effect = _api_error(404)
        with pytest.raises(genai_errors.ClientError):
            list(gc.generate_with_retry(_user(), streaming=True, max_retries=5))
        assert gc._client.models.generate_content_stream.call_count == 1

    def test_server_errors_still_retry(self, no_sleep):
        gc = self._client()
        ok = MagicMock(candidates=[])
        gc._client.models.generate_content.side_effect = [
            _api_error(503),
            _api_error(429),
            ok,
        ]
        assert gc.generate_with_retry(_user(), max_retries=5) is ok
        assert gc._client.models.generate_content.call_count == 3

    def test_successful_login_rebuilds_client(self, no_sleep):
        """auto_reauth: a successful interactive login must be followed by a
        client rebuild, or the stale client keeps failing (pre-0.6.0)."""
        from google.auth.exceptions import RefreshError

        gc = self._client(_cfg(auto_reauth=True))
        stale = gc._client
        stale.models.generate_content.side_effect = RefreshError(
            "Reauthentication is needed"
        )
        fresh = MagicMock()
        ok = MagicMock(candidates=[])
        fresh.models.generate_content.return_value = ok
        with (
            patch("greycloud.client._auto_reauth_allowed", return_value=True),
            patch.object(gc, "_force_reauth", return_value=True) as login,
            patch("greycloud.client.create_client", return_value=fresh),
        ):
            assert gc.generate_with_retry(_user(), max_retries=3) is ok
        assert login.call_count == 1
        assert gc._client is fresh


class TestAsyncRetry:
    def _client(self, **kw):
        with patch("greycloud.async_client.create_client", return_value=MagicMock()):
            return GreyCloudAsyncClient(_cfg(), **kw)

    def test_client_errors_fail_fast(self):
        ac = self._client()
        calls = []

        async def gen(**kw):
            calls.append(kw)
            raise _api_error(404)

        ac._client.aio.models.generate_content = gen
        with patch("greycloud.async_client.asyncio.sleep") as sl:
            with pytest.raises(genai_errors.ClientError):
                asyncio.run(ac.generate_with_retry(_user(), max_retries=5))
        assert len(calls) == 1
        sl.assert_not_called()

    def test_stream_holds_concurrency_slot_until_exhausted(self):
        """max_concurrency=1 must serialize streams: the SDK stream is lazy,
        so the slot has to cover iteration, not just stream creation."""
        ac = self._client(max_concurrency=1)
        active = 0
        peak = 0

        async def make_stream(**kw):
            async def gen():
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                for _ in range(3):
                    await asyncio.sleep(0.01)
                    chunk = MagicMock()
                    chunk.usage_metadata = None
                    chunk.candidates = [MagicMock()]
                    chunk.candidates[0].finish_reason = None
                    chunk.candidates[0].content.parts = [
                        MagicMock(text="x", thought=False)
                    ]
                    yield chunk
                active -= 1

            return gen()

        ac._client.aio.models.generate_content_stream = make_stream

        async def consume():
            return [c async for c in ac.generate_content_stream(_user())]

        async def main():
            return await asyncio.gather(*(consume() for _ in range(4)))

        results = asyncio.run(main())
        assert all(r == ["x", "x", "x"] for r in results)
        assert peak == 1


def test_rate_limiter_limits_context_holds_semaphore():
    rl = VertexRateLimiter(rpm=1000, tpm=10_000, max_concurrency=1)

    async def main():
        async with rl.limits(1):
            assert rl._semaphore.locked()
        assert not rl._semaphore.locked()

    asyncio.run(main())


# ---------------------------------------------------------------------------
# Automatic continuation (F3)
# ---------------------------------------------------------------------------


class TestAutomaticContinuation:
    def _real_sdk_client(self, cfg):
        from google import genai
        from google.auth.credentials import AnonymousCredentials

        gc = object.__new__(GreyCloudClient)
        gc.config = cfg
        gc._client = genai.Client(
            vertexai=True,
            project="p",
            location="us-east4",
            credentials=AnonymousCredentials(),
        )
        return gc

    def _fake_generate(self, calls):
        def fake(self, *, model, contents, config=None):
            calls.append(config)
            if len(calls) == 1:
                return types.GenerateContentResponse(
                    candidates=[
                        types.Candidate(
                            content=types.Content(
                                role="model", parts=[types.Part(text="part-1 ")]
                            ),
                            finish_reason=types.FinishReason.CONTINUATION,
                            continuation_token=b"tok1",
                        )
                    ]
                )
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role="model", parts=[types.Part(text="part-2")]
                        ),
                        finish_reason=types.FinishReason.STOP,
                    )
                ]
            )

        return fake

    def test_default_one_call_is_one_request_and_warns(self, caplog):
        gc = self._real_sdk_client(_cfg())
        calls = []
        with patch.object(
            genai_models.Models, "_generate_content", self._fake_generate(calls)
        ):
            with caplog.at_level(logging.WARNING, logger="greycloud.client"):
                resp = gc.generate_content(_user(), model="gemini-4-carbon")
        assert len(calls) == 1
        assert calls[0].automatic_continuation is False
        assert resp.text == "part-1 "
        assert "CONTINUATION" in caplog.text

    def test_opt_in_restores_sdk_continuation(self):
        gc = self._real_sdk_client(_cfg(automatic_continuation=True))
        calls = []
        with patch.object(
            genai_models.Models, "_generate_content", self._fake_generate(calls)
        ):
            gc.generate_content(_user(), model="gemini-4-carbon")
        assert len(calls) == 2

    def test_per_call_override(self):
        with patch("greycloud.client.create_client", return_value=MagicMock()):
            gc = GreyCloudClient(_cfg())
        assert (
            gc._build_generate_config(model="gemini-3.8-flash").automatic_continuation
            is False
        )
        assert (
            gc._build_generate_config(
                model="gemini-4-carbon", automatic_continuation=True
            ).automatic_continuation
            is True
        )

    def test_async_builder_sends_flag(self):
        with patch("greycloud.async_client.create_client", return_value=MagicMock()):
            ac = GreyCloudAsyncClient(_cfg())
        assert (
            ac._build_generate_config(model="gemini-4-carbon").automatic_continuation
            is False
        )
        assert (
            ac._build_generate_config(model="gemini-3.8-flash").automatic_continuation
            is False
        )

    def test_config_flag_must_be_bool(self):
        with pytest.raises(TypeError):
            _cfg(automatic_continuation="false")


# ---------------------------------------------------------------------------
# count_tokens fallback (F14)
# ---------------------------------------------------------------------------


class TestCountTokensFallback:
    def test_content_text_chars_shapes(self):
        assert content_text_chars(None) == 0
        assert content_text_chars("abcd") == 4
        assert content_text_chars([types.Content(role="model")]) == 0
        assert (
            content_text_chars([{"role": "user", "parts": [{"text": "abcdefgh"}]}]) == 8
        )
        assert content_text_chars([{"role": "user"}]) == 0
        assert content_text_chars(_user("abc")) == 3

    def test_sync_fallback_tolerates_none_parts_and_dicts(self):
        with patch("greycloud.client.create_client", return_value=MagicMock()):
            gc = GreyCloudClient(_cfg())
        gc._client.models.count_tokens.side_effect = _api_error(503)
        contents = [
            types.Content(role="model"),
            {"role": "user", "parts": [{"text": "x" * 4000}]},
        ]
        assert gc.count_tokens(contents) == 1000

    def test_async_fallback_counts_dict_text(self):
        with patch("greycloud.async_client.create_client", return_value=MagicMock()):
            ac = GreyCloudAsyncClient(_cfg())

        async def boom(**kw):
            raise _api_error(503)

        ac._client.aio.models.count_tokens = boom
        contents = [{"role": "user", "parts": [{"text": "x" * 4000}]}]
        assert asyncio.run(ac.count_tokens(contents)) == 1000


# ---------------------------------------------------------------------------
# Default location (F7)
# ---------------------------------------------------------------------------


def test_default_location_is_global(monkeypatch):
    monkeypatch.delenv("LOCATION", raising=False)
    monkeypatch.delenv("GCP_LOCATION", raising=False)
    cfg = GreyCloudConfig(project_id="p")
    assert cfg.location == "global"
    assert (
        gauth.endpoint_for_location(cfg.location) == "https://aiplatform.googleapis.com"
    )


def test_location_env_still_wins(monkeypatch):
    monkeypatch.setenv("LOCATION", "europe-west4")
    assert GreyCloudConfig(project_id="p").location == "europe-west4"
