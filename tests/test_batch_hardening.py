"""Batch regression tests for the 0.6.0 hardening pass."""

import json
from unittest.mock import MagicMock, patch

import pytest
from google.auth.credentials import AnonymousCredentials
from google.genai import types

from greycloud.batch import GreyCloudBatch, _location_from_job_name
from greycloud.config import GreyCloudConfig

pytestmark = pytest.mark.batch


@pytest.fixture(autouse=True)
def _resolved_credentials():
    """Storage credentials for tests that stub out create_client."""
    with patch("greycloud.auth.get_credentials", return_value=AnonymousCredentials()):
        yield


def _cfg(**kw):
    kw.setdefault("project_id", "p")
    kw.setdefault("batch_gcs_bucket", "b")
    return GreyCloudConfig(**kw)


def _upload(batch, requests, model=None):
    """Run upload_batch_requests_to_gcs with mocked GCS; return parsed lines."""
    batch._storage_client = None
    with (
        patch("greycloud.batch.create_client", return_value=MagicMock()),
        patch("greycloud.batch.storage") as storage,
    ):
        blob = storage.Client.return_value.bucket.return_value.blob.return_value
        uri = batch.upload_batch_requests_to_gcs(requests, "b", model=model)
        text = blob.upload_from_string.call_args[0][0]
    return uri, [json.loads(line)["request"] for line in text.splitlines()]


class TestBatchSerialization:
    def test_file_inline_and_function_parts_serialize(self):
        req = types.InlinedRequest(
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_uri(
                            file_uri="gs://b/doc.pdf", mime_type="application/pdf"
                        ),
                        types.Part.from_bytes(data=b"\x89PNG", mime_type="image/png"),
                        types.Part.from_text(text="describe"),
                    ],
                ),
                types.Content(
                    role="model",
                    parts=[types.Part.from_function_call(name="f", args={"a": 1})],
                ),
            ]
        )
        _, (line,) = _upload(GreyCloudBatch(_cfg()), [req], model="gemini-3.8-flash")
        parts = line["contents"][0]["parts"]
        assert parts[0] == {
            "fileData": {"fileUri": "gs://b/doc.pdf", "mimeType": "application/pdf"}
        }
        assert parts[1] == {"inlineData": {"data": "iVBORw==", "mimeType": "image/png"}}
        assert parts[2] == {"text": "describe"}
        assert line["contents"][1]["parts"][0] == {
            "functionCall": {"name": "f", "args": {"a": 1}}
        }
        assert "model" not in line  # never "model": null

    def test_typed_config_fields_forwarded(self):
        cfg = types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=50,
            response_mime_type="application/json",
            response_schema={"type": "OBJECT", "properties": {"a": {"type": "STRING"}}},
            response_json_schema={"type": "object"},
            safety_settings=[
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}
            ],
            tools=[types.Tool(google_search=types.GoogleSearch())],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="AUTO")
            ),
            system_instruction="be brief",
            labels={"id": "123"},
            automatic_continuation=False,
        )
        req = types.InlinedRequest(
            contents=[{"role": "user", "parts": [{"text": "q"}]}], config=cfg
        )
        _, (line,) = _upload(GreyCloudBatch(_cfg()), [req], model="gemini-3.8-flash")
        gen = line["generationConfig"]
        assert gen["temperature"] == 0.2
        assert gen["maxOutputTokens"] == 50
        assert gen["responseSchema"]["properties"]["a"]["type"] == "STRING"
        assert gen["responseJsonSchema"] == {"type": "object"}
        assert line["safetySettings"] == [
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}
        ]
        assert line["tools"] == [{"googleSearch": {}}]
        assert line["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"
        assert line["systemInstruction"] == {
            "role": "user",
            "parts": [{"text": "be brief"}],
        }
        for dropped in ("labels", "automaticContinuation", "safetySettings", "tools"):
            assert dropped not in gen
        assert "labels" not in line

    def test_job_model_drives_gemini4_sanitization(self):
        req = types.InlinedRequest(
            model="gemini-3.8-flash",
            contents=[{"role": "user", "parts": [{"text": "q"}]}],
            config=types.GenerateContentConfig(temperature=0.3),
        )
        _, (line,) = _upload(GreyCloudBatch(_cfg()), [req], model="gemini-4-carbon")
        assert "temperature" not in line["generationConfig"]


class TestBatchConfigDefaults:
    def test_gemini4_config_thinking_and_output_applied(self):
        batch = GreyCloudBatch(
            _cfg(thinking_level="LOW", include_thoughts=False, max_output_tokens=777)
        )
        req = types.InlinedRequest(
            contents=[{"role": "user", "parts": [{"text": "q"}]}]
        )
        _, (line,) = _upload(batch, [req], model="gemini-4-carbon")
        assert line["generationConfig"] == {
            "maxOutputTokens": 777,
            "thinkingConfig": {"thinkingLevel": "LOW", "includeThoughts": False},
        }

    def test_gemini4_defaults_medium_and_thoughts(self):
        req = types.InlinedRequest(
            contents=[{"role": "user", "parts": [{"text": "q"}]}]
        )
        _, (line,) = _upload(GreyCloudBatch(_cfg()), [req], model="gemini-4-carbon")
        assert line["generationConfig"]["thinkingConfig"] == {
            "thinkingLevel": "MEDIUM",
            "includeThoughts": True,
        }

    def test_request_settings_win_over_config(self):
        batch = GreyCloudBatch(_cfg(thinking_level="LOW", max_output_tokens=777))
        req = types.InlinedRequest(
            contents=[{"role": "user", "parts": [{"text": "q"}]}],
            config=types.GenerateContentConfig(
                max_output_tokens=5,
                thinking_config=types.ThinkingConfig(thinking_level="HIGH"),
            ),
        )
        _, (line,) = _upload(batch, [req], model="gemini-4-carbon")
        assert line["generationConfig"]["maxOutputTokens"] == 5
        assert line["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "HIGH"

    def test_non_gemini4_config_thinking_level(self):
        batch = GreyCloudBatch(_cfg(thinking_level="HIGH"))
        req = types.InlinedRequest(
            contents=[{"role": "user", "parts": [{"text": "q"}]}]
        )
        _, (line,) = _upload(batch, [req], model="gemini-3.8-flash")
        assert line["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "HIGH"}


class TestBatchNamingAndDownload:
    def test_same_second_uploads_get_distinct_blobs(self):
        batch = GreyCloudBatch(_cfg())
        req = types.InlinedRequest(
            contents=[{"role": "user", "parts": [{"text": "q"}]}]
        )
        uri1, _ = _upload(batch, [req])
        uri2, _ = _upload(batch, [req])
        assert uri1 != uri2

    def test_same_second_jobs_get_distinct_results_prefixes(self):
        batch = GreyCloudBatch(_cfg())
        batch._batch_client = MagicMock()
        req = types.InlinedRequest(
            contents=[{"role": "user", "parts": [{"text": "q"}]}]
        )
        with (
            patch("greycloud.batch.create_client", return_value=MagicMock()),
            patch("greycloud.batch.storage"),
        ):
            batch.create_batch_job([req], model="gemini-3.8-flash", bucket_name="b")
            batch.create_batch_job([req], model="gemini-3.8-flash", bucket_name="b")
        dests = [
            c.kwargs["config"].dest.gcs_uri
            for c in batch._batch_client.batches.create.call_args_list
        ]
        assert len(set(dests)) == 2

    def test_download_scopes_prefix_and_picks_newest(self, tmp_path):
        batch = GreyCloudBatch(_cfg())
        job = MagicMock()
        job.dest.gcs_uri = "gs://b/batch_results/results_X"
        old, new = MagicMock(), MagicMock()
        old.name = (
            "batch_results/results_X/prediction-model-2026-01-01/predictions.jsonl"
        )
        new.name = (
            "batch_results/results_X/prediction-model-2026-02-01/predictions.jsonl"
        )
        bucket = MagicMock()
        bucket.list_blobs.return_value = [new, old]
        batch._storage_client = MagicMock()
        batch._storage_client.bucket.return_value = bucket
        with patch("greycloud.batch.GCS_AVAILABLE", True):
            batch.download_batch_results(job, tmp_path / "out.jsonl")
        bucket.list_blobs.assert_called_once_with(prefix="batch_results/results_X/")
        new.download_to_filename.assert_called_once()
        old.download_to_filename.assert_not_called()


class TestBatchStorageCredentials:
    def test_storage_uses_genai_client_credentials(self):
        """Resolved once through greycloud.auth.get_credentials, which is also
        the function applications replace to supply their own identity."""
        batch = GreyCloudBatch(_cfg(sa_email="sa@p.iam.gserviceaccount.com"))
        creds = AnonymousCredentials()
        with (
            patch("greycloud.batch.GCS_AVAILABLE", True),
            patch("greycloud.auth.get_credentials", return_value=creds) as resolve,
            patch("greycloud.batch.storage") as storage,
        ):
            batch.storage_client
        assert storage.Client.call_args.kwargs["credentials"] is creds
        assert resolve.call_count == 1

    def test_storage_falls_back_to_get_credentials(self):
        batch = GreyCloudBatch(_cfg())
        genai_client = MagicMock()
        resolved = object()
        with (
            patch("greycloud.batch.GCS_AVAILABLE", True),
            patch("greycloud.batch.create_client", return_value=genai_client),
            patch("greycloud.auth.get_credentials", return_value=resolved),
            patch("greycloud.batch.storage") as storage,
        ):
            batch.storage_client
        assert storage.Client.call_args.kwargs["credentials"] is resolved


class TestBatchMonitor:
    def test_location_from_job_name(self):
        assert (
            _location_from_job_name(
                "projects/p/locations/us-central1/batchPredictionJobs/1"
            )
            == "us-central1"
        )
        assert _location_from_job_name("jobs/1") is None

    def test_transient_poll_failures_are_tolerated(self):
        batch = GreyCloudBatch(_cfg())
        job = MagicMock(name="job")
        job.name = "projects/p/locations/global/batchPredictionJobs/1"
        done = MagicMock(done=True, error=None, state="JOB_STATE_SUCCEEDED")
        client = MagicMock()
        client.batches.get.side_effect = [RuntimeError("503")] * 2 + [done]
        with (
            patch("greycloud.batch.time.sleep"),
            patch("greycloud.batch.create_client", return_value=client) as cc,
        ):
            # Only one location (global) so each failure is one failed round.
            batch.config.location = "global"
            batch.config.batch_location = "global"
            with patch(
                "greycloud.batch._location_from_job_name", return_value="global"
            ):
                result = batch.monitor_batch_job(job, poll_interval=1)
        assert result is done
        # Monitor clients are cached, not rebuilt per poll.
        assert cc.call_count <= 2

    def test_gives_up_after_consecutive_failures_with_cause(self):
        batch = GreyCloudBatch(_cfg())
        job = MagicMock()
        job.name = "projects/p/locations/global/batchPredictionJobs/1"
        client = MagicMock()
        boom = RuntimeError("503 unavailable")
        client.batches.get.side_effect = boom
        with (
            patch("greycloud.batch.time.sleep"),
            patch("greycloud.batch.create_client", return_value=client),
        ):
            with pytest.raises(RuntimeError, match="consecutive") as ei:
                batch.monitor_batch_job(job, poll_interval=1)
        assert ei.value.__cause__ is boom
