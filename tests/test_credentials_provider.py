"""GreyCloudConfig.credentials_provider: one identity, everywhere, renewable."""

import asyncio
import functools
import copy
import logging
import threading
from unittest.mock import patch

import google.auth
import pytest
import requests
from google.auth import exceptions as ga_exceptions

from greycloud import (
    GreyCloudAsyncClient,
    GreyCloudBatch,
    GreyCloudCache,
    GreyCloudClient,
    GreyCloudConfig,
    grounding,
)
from greycloud.auth import create_client
from greycloud.credentials import ProvidedCredentials
from greycloud.errors import CredentialsProviderError, is_auth_error

from .wire import FakeCredentials, user, vertex  # noqa: F401

DATASTORE = "projects/p/locations/us/collections/default_collection/dataStores/d"
REVOKED = ga_exceptions.RefreshError("invalid_grant: Invalid JWT Signature.")


def cfg(provider, **kw):
    kw.setdefault("location", "us")
    return GreyCloudConfig(project_id="p", credentials_provider=provider, **kw)


@pytest.fixture(autouse=True)
def _no_other_identity(monkeypatch):
    """Any look at ADC or the built-in chain fails the test (gcloud is blocked
    by conftest)."""

    class OtherIdentity(BaseException):
        pass

    def refuse(*a, **k):
        raise OtherIdentity("tried another identity")

    monkeypatch.setattr(google.auth, "default", refuse)
    monkeypatch.setattr("greycloud.auth.get_credentials", refuse)
    monkeypatch.setattr("greycloud.grounding.get_credentials", refuse)
    monkeypatch.setattr("greycloud.client.time.sleep", lambda s: None)


@pytest.fixture
def search(monkeypatch):
    """Fake Discovery Engine; records the token of each search."""
    calls = []
    statuses = []

    def post(url, json=None, headers=None, timeout=None):
        calls.append((url, headers["Authorization"].removeprefix("Bearer ")))
        response = requests.Response()
        response.status_code = statuses.pop(0) if statuses else 200
        response._content = b'{"results": []}'
        return response

    monkeypatch.setattr(grounding.requests, "post", post)
    post.calls, post.statuses = calls, statuses
    return post


def test_every_client_uses_the_provided_identity(vertex, search):  # noqa: F811
    config = cfg(
        lambda: FakeCredentials("sa"),
        use_vertex_ai_search=True,
        vertex_ai_search_datastore=DATASTORE,
    )
    client = GreyCloudClient(config)
    client.generate_content(user())
    client.count_tokens(user())
    list(client.generate_with_retry(user(), streaming=True))
    GreyCloudCache(config).get_cache("cachedContents/1")

    async def main():
        aclient = GreyCloudAsyncClient(config)
        await aclient.generate_content(user(), grounding=False)

    asyncio.run(main())
    batch = GreyCloudBatch(config)
    batch.batch_client.batches.get(
        name="projects/p/locations/global/batchPredictionJobs/1"
    )
    assert set(vertex.tokens) == {"sa-1"} and len(vertex.tokens) == 6
    assert [token for _, token in search.calls] == ["sa-1"] * len(search.calls)
    assert search.calls

    with patch("greycloud.batch.storage") as storage:
        batch.storage_client
    storage_creds = storage.Client.call_args.kwargs["credentials"]
    assert isinstance(storage_creds, ProvidedCredentials)
    storage_creds.refresh(None)
    assert storage_creds.token == "sa-1"


class TestNoFallback:
    @pytest.mark.parametrize("bad", [None, "ya29.secret", object()])
    def test_wrong_return_type(self, bad):
        """None in particular: the SDK would replace it with ADC."""
        for build in (
            lambda: GreyCloudClient(cfg(lambda: bad)),
            lambda: GreyCloudAsyncClient(cfg(lambda: bad)),
            lambda: GreyCloudBatch(cfg(lambda: bad)).client,
            lambda: GreyCloudBatch(cfg(lambda: bad)).storage_client,
            lambda: GreyCloudCache(cfg(lambda: bad)).client,
        ):
            with pytest.raises(CredentialsProviderError) as caught:
                build()
            assert "secret" not in str(caught.value)

    def test_auto_reauth_never_runs_gcloud(self, vertex, monkeypatch):  # noqa: F811
        monkeypatch.setattr("greycloud.client._auto_reauth_allowed", lambda f: True)
        monkeypatch.setattr(
            "greycloud.async_client._auto_reauth_allowed", lambda f: True
        )

        def expired():
            raise ValueError("token expired, reauth, login")

        with pytest.raises(CredentialsProviderError):
            GreyCloudClient(cfg(expired, auto_reauth=True))

        broken = cfg(lambda: FakeCredentials(refresh_error=REVOKED), auto_reauth=True)
        with pytest.raises(ga_exceptions.RefreshError):
            GreyCloudClient(broken).generate_with_retry(user(), max_retries=1)

        async def main():
            client = GreyCloudAsyncClient(broken)
            with pytest.raises(ga_exceptions.RefreshError):
                await client.generate_with_retry(user(), max_retries=0)

        asyncio.run(main())
        assert not vertex.requests

    def test_conflicting_identity_settings_are_rejected(self, monkeypatch):
        with pytest.raises(ValueError, match="use_api_key"):
            cfg(FakeCredentials, use_api_key=True)
        monkeypatch.setenv("SA_EMAIL", "other@p.iam.gserviceaccount.com")
        with pytest.raises(ValueError, match="SA_EMAIL"):
            cfg(FakeCredentials)
        cfg(FakeCredentials, sa_email=None)
        with pytest.raises(ValueError):
            create_client(
                "p", "us", sa_email="x@p", credentials_provider=FakeCredentials
            )
        with pytest.raises(TypeError) as caught:
            cfg("ya29.secret")
        assert "secret" not in str(caught.value)


class TestRecovery:
    def test_repaired_key_works_without_a_restart(self, vertex):  # noqa: F811
        state = {"creds": lambda: FakeCredentials(refresh_error=REVOKED)}
        client = GreyCloudClient(cfg(lambda: state["creds"]()))
        with pytest.raises(ga_exceptions.RefreshError):
            client.generate_with_retry(user(), max_retries=0)
        state["creds"] = lambda: 1 / 0  # half-written key file
        with pytest.raises(RuntimeError) as caught:
            client.generate_with_retry(user(), max_retries=0)
        assert "gcloud" not in str(caught.value)
        assert is_auth_error(caught.value)
        state["creds"] = lambda: FakeCredentials("new")
        assert client.generate_with_retry(user(), max_retries=0).text == "ok"
        assert vertex.tokens == ["new-1"]

    def test_server_side_revocation_reloads(self, vertex):  # noqa: F811
        names = iter(["old", "new"])
        client = GreyCloudClient(cfg(lambda: FakeCredentials(next(names))))
        vertex.script = [401]
        assert client.generate_with_retry(user()).text == "ok"
        assert vertex.tokens == ["old-1", "new-1"]

    def test_clients_without_a_retry_loop_recover_too(self):
        old = FakeCredentials("old")
        loaded = [old, FakeCredentials("new")]
        creds = ProvidedCredentials(lambda: loaded.pop(0))
        creds.refresh(None)
        assert creds.token == "old-1"
        old.refresh_error = REVOKED
        creds.refresh(None)
        assert creds.token == "new-1"

    def test_key_replaced_before_the_first_call(self, vertex):  # noqa: F811
        """However old the loaded key is, its first failure reloads."""
        state = {"creds": FakeCredentials(refresh_error=REVOKED)}
        cache = GreyCloudCache(cfg(lambda: state["creds"]))
        cache.client
        state["creds"] = FakeCredentials("new")
        cache.get_cache("cachedContents/1")
        assert vertex.tokens == ["new-1"]

    def test_shared_credentials_object_gets_a_new_token(
        self, vertex, search  # noqa: F811
    ):
        shared = FakeCredentials("shared")
        config = cfg(lambda: shared, vertex_ai_search_datastore=DATASTORE)
        client = GreyCloudClient(config)
        vertex.script = [401]
        assert client.generate_with_retry(user()).text == "ok"
        assert vertex.tokens == ["shared-1", "shared-2"]
        search.statuses.append(401)
        grounding.search_sources(config, "q")
        grounding.search_sources(config, "q")
        assert [t for _, t in search.calls] == ["shared-2", "shared-3"]

    def test_concurrent_refreshes_mint_one_token(self):
        class Slow(FakeCredentials):
            def refresh(self, request):
                threading.Event().wait(0.05)  # time.sleep is patched here
                super().refresh(request)

        inner = Slow("t")
        creds = ProvidedCredentials(lambda: inner)
        start = threading.Barrier(8)

        def use():
            start.wait()
            creds.refresh(None)

        threads = [threading.Thread(target=use) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert inner.refreshes == 1

    def test_network_failure_keeps_the_loaded_key(self):
        calls = []
        inner = FakeCredentials(refresh_error=ga_exceptions.TransportError("down"))
        creds = ProvidedCredentials(lambda: calls.append(1) or inner)
        for _ in range(2):
            with pytest.raises(ga_exceptions.TransportError):
                creds.refresh(None)
        inner.refresh_error = None
        creds.refresh(None)
        assert creds.valid and len(calls) == 1

    def test_service_account_key_gets_a_scope(self):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from google.oauth2 import service_account

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        info = {
            "type": "service_account",
            "client_email": "throwaway@example.invalid",
            "token_uri": "https://example.invalid/token",
            "private_key": key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ).decode(),
        }
        creds = ProvidedCredentials(
            lambda: service_account.Credentials.from_service_account_info(info)
        )
        assert creds._inner.scopes == [
            "https://www.googleapis.com/auth/cloud-platform"
        ] or creds._inner.scopes == ("https://www.googleapis.com/auth/cloud-platform",)
        # A static token is used as it is.
        static = google.auth.credentials.AnonymousCredentials()
        static.token = "t"
        assert ProvidedCredentials(lambda: static).token == "t"


class TestGrounding:
    def cfg(self, provider):
        return cfg(provider, vertex_ai_search_datastore=DATASTORE)

    def test_not_shared_between_providers_but_reused_within_one(self, search):
        a = self.cfg(lambda: FakeCredentials("a"))
        b = self.cfg(lambda: FakeCredentials("b"))
        for config in (a, b, a, b):
            grounding.search_sources(config, "q")
        assert [t for _, t in search.calls] == ["a-1", "b-1", "a-1", "b-1"]
        a.credentials_provider = lambda: FakeCredentials("c")
        grounding.search_sources(a, "q")
        assert search.calls[-1][1] == "c-1"

    def test_copied_config_does_not_share_credentials(self, search):
        config = self.cfg(lambda: FakeCredentials("a"))
        grounding.search_sources(config, "q")
        duplicate = copy.deepcopy(config)
        duplicate.credentials_provider = lambda: FakeCredentials("b")
        for c in (duplicate, config):
            grounding.search_sources(c, "q")
        assert [t for _, t in search.calls] == ["a-1", "b-1", "a-1"]

    def test_401_reloads_on_the_next_search(self, search):
        names = iter(["old", "new"])
        config = self.cfg(lambda: FakeCredentials(next(names)))
        search.statuses.append(401)
        assert grounding.search_sources(config, "q") == []
        grounding.search_sources(config, "q")
        assert [t for _, t in search.calls] == ["old-1", "new-1"]

    def test_failure_degrades_without_another_identity(self, search, caplog):
        def broken():
            raise ValueError("-----BEGIN PRIVATE KEY----- abc")

        assert grounding.search_sources(self.cfg(broken), "q") == []
        assert not search.calls
        assert "ValueError" in caplog.text or "Provider" in caplog.text
        assert "PRIVATE KEY" not in caplog.text


def test_replaced_get_credentials_does_not_reuse_earlier_credentials(monkeypatch):
    """The downstream app's current approach keeps working."""
    config = GreyCloudConfig(project_id="p", location="us")
    for name in ("first", "second"):
        monkeypatch.setattr(
            grounding, "get_credentials", lambda name=name, **kw: FakeCredentials(name)
        )
        headers, _ = grounding._build_headers(config)
        assert headers["Authorization"] == f"Bearer {name}-1"


def test_replaced_get_credentials_covers_generation_and_storage(
    vertex, monkeypatch  # noqa: F811
):
    creds = FakeCredentials("app")
    seen = []

    def app_get_credentials(
        project_id, sa_email=None, use_api_key=False, api_key_file="", auto_reauth=False
    ):
        seen.append(project_id)
        return creds

    monkeypatch.setattr("greycloud.auth.get_credentials", app_get_credentials)
    config = GreyCloudConfig(project_id="p", location="us")
    client = GreyCloudClient(config)
    vertex.script = [401]
    client.generate_with_retry(user())
    assert set(vertex.tokens) == {"app-1"} and len(seen) == 2
    with patch("greycloud.batch.storage") as storage:
        GreyCloudBatch(config).storage_client
    assert storage.Client.call_args.kwargs["credentials"] is creds


def test_secrets_stay_out_of_reprs_errors_and_logs(caplog, vertex):  # noqa: F811
    secret = "-----BEGIN PRIVATE KEY----- hunter2"

    def load(key):
        raise ValueError(f"could not parse {key}")

    config = cfg(functools.partial(load, secret))
    assert "hunter2" not in repr(config)
    with pytest.raises(CredentialsProviderError) as caught:
        GreyCloudClient(config)
    error = caught.value
    assert "hunter2" not in str(error) and "ValueError" in str(error)
    assert error.__cause__ is None and error.__context__ is None

    good = [FakeCredentials("tok")]
    config = cfg(lambda: good.pop() if good else load(secret))
    client = GreyCloudClient(config)
    vertex.script = [401, 401]
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(RuntimeError) as failed:
            client.generate_with_retry(user(), max_retries=1)
    assert "hunter2" not in str(failed.value) + caplog.text
    assert "tok-1" not in str(failed.value) + caplog.text
    creds = ProvidedCredentials(lambda: FakeCredentials("tok"))
    creds.refresh(None)
    assert "tok" not in repr(creds) + str(creds)


def test_fallbacks_to_other_identities_are_logged(monkeypatch, caplog):
    monkeypatch.undo()
    from greycloud import auth

    def no_adc(**kw):
        raise ga_exceptions.DefaultCredentialsError("bad key at /secret/path")

    monkeypatch.setattr(google.auth, "default", no_adc)
    monkeypatch.setattr(auth.subprocess, "check_output", lambda *a, **k: "tok\n")
    auth.get_credentials("p")
    assert "Application Default Credentials failed" in caplog.text
    assert "gcloud" in caplog.text and "/secret/path" not in caplog.text
