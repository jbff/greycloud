"""Pytest configuration and fixtures"""

import os
import socket
import subprocess
import tempfile

import pytest
from unittest.mock import MagicMock, patch

# Set test environment variables
os.environ.setdefault("PROJECT_ID", "test-project-id")
os.environ.setdefault("LOCATION", "us-east4")
os.environ.setdefault("GCP_PROJECT", "test-project-id")
os.environ.setdefault("GCP_LOCATION", "us-east4")

# Auto-reauth must never fire during tests: unset any AUTO_REAUTH the user
# may have exported (auth.py additionally hard-blocks browser login under
# pytest via the PYTEST_CURRENT_TEST guard).
os.environ.pop("AUTO_REAUTH", None)

# Never let the developer's own identity or SDK settings into a test: no key
# files, no gcloud configuration, no metadata server, no transport overrides.
for _name in (
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_GENAI_HTTP_CLIENT",
    "GOOGLE_GENAI_API_VERSION",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_API_USE_CLIENT_CERTIFICATE",
    "GOOGLE_API_USE_MTLS_ENDPOINT",
    "SA_EMAIL",
    "USE_API_KEY",
):
    os.environ.pop(_name, None)
os.environ["CLOUDSDK_CONFIG"] = tempfile.mkdtemp(prefix="greycloud-tests-")
os.environ["NO_GCE_CHECK"] = "true"


class BlockedInTests(BaseException):
    """Outside network access or a gcloud run was attempted during a test.

    A BaseException so that no `except Exception` fallback can swallow it.
    """


_LOOPBACK = ("127.0.0.1", "::1", "localhost", b"localhost", None, "")


@pytest.fixture(autouse=True)
def _no_outside_access(monkeypatch):
    """Real calls cost money: allow loopback only, and never run gcloud."""
    real = {
        name: getattr(socket.socket, name)
        for name in ("connect", "connect_ex", "sendto")
    }
    real_getaddrinfo = socket.getaddrinfo
    real_popen_init = subprocess.Popen.__init__

    def guard(name):
        def guarded(self, *args):
            address = args[-1]
            if self.family in (socket.AF_INET, socket.AF_INET6) and (
                address[0] not in _LOOPBACK
            ):
                raise BlockedInTests(f"network access to {address!r}")
            return real[name](self, *args)

        return guarded

    def getaddrinfo(host, *args, **kwargs):
        if host not in _LOOPBACK:
            raise BlockedInTests(f"DNS lookup of {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    def popen_init(self, args, *rest, **kwargs):
        program = args if isinstance(args, str) else str(args[0])
        if "gcloud" in program:
            raise BlockedInTests(f"running {program!r}")
        return real_popen_init(self, args, *rest, **kwargs)

    for name in real:
        monkeypatch.setattr(socket.socket, name, guard(name))
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(subprocess.Popen, "__init__", popen_init)


@pytest.fixture
def mock_genai_client():
    """Mock genai.Client"""
    client = MagicMock()
    client.models = MagicMock()
    return client


@pytest.fixture
def mock_storage_client():
    """Mock google.cloud.storage.Client"""
    client = MagicMock()
    bucket = MagicMock()
    blob = MagicMock()
    client.bucket.return_value = bucket
    bucket.blob.return_value = blob
    return client


@pytest.fixture
def mock_credentials():
    """Mock Google credentials"""
    creds = MagicMock()
    creds.token = "test-token"
    creds.expired = False
    creds.valid = True
    return creds


@pytest.fixture
def sample_config():
    """Sample GreyCloudConfig for testing"""
    from greycloud.config import GreyCloudConfig
    import subprocess

    with patch.object(subprocess, "run") as mock_run:
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = "test-project-id"
        config = GreyCloudConfig(
            project_id="test-project-id",
            location="us-east4",
            use_api_key=False,
            sa_email=None,
        )
    return config


@pytest.fixture
def sample_config_with_api_key():
    """Sample GreyCloudConfig with API key for testing"""
    from greycloud.config import GreyCloudConfig

    with patch("greycloud.config.subprocess") as mock_subprocess:
        mock_subprocess.run.return_value.returncode = 0
        mock_subprocess.run.return_value.stdout = "test-project-id"
        config = GreyCloudConfig(
            project_id="test-project-id",
            location="us-east4",
            use_api_key=True,
            api_key_file="test_api_key.txt",
        )
    return config


@pytest.fixture
def sample_contents():
    """Sample Content objects for testing"""
    from google.genai import types

    return [
        types.Content(
            role="user", parts=[types.Part.from_text(text="Hello, how are you?")]
        )
    ]


@pytest.fixture
def mock_batch_job():
    """Mock BatchJob object"""
    from google.genai import types

    job = MagicMock(spec=types.BatchJob)
    job.name = "projects/test-project/locations/global/batches/test-batch"
    job.state = "JOB_STATE_PENDING"
    job.done = False
    job.error = None

    dest = MagicMock()
    dest.gcs_uri = "gs://test-bucket/batch_results/results.jsonl"
    job.dest = dest

    return job


@pytest.fixture
def mock_generate_response():
    """Mock GenerateContentResponse"""
    from google.genai import types

    response = MagicMock(spec=types.GenerateContentResponse)
    response.text = "This is a test response"
    response.candidates = [MagicMock()]
    response.candidates[0].content = MagicMock()
    response.candidates[0].content.parts = [MagicMock()]
    response.candidates[0].content.parts[0].text = "This is a test response"
    return response


@pytest.fixture(autouse=True)
def _clear_grounding_credentials_cache():
    """Grounding caches credentials per config; isolate tests from each other."""
    from greycloud.grounding import _clear_credentials_cache

    _clear_credentials_cache()
    yield
    _clear_credentials_cache()
