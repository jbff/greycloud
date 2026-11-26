"""
Batch processing utilities for GreyCloud
"""

import json
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from google import genai
from google.genai import types

try:
    from google.cloud import storage

    GCS_AVAILABLE = True
except ImportError:
    # Keep a storage name available for tests to patch, even when the
    # google-cloud-storage package is not installed.
    storage = None  # type: ignore[assignment]
    GCS_AVAILABLE = False

from .config import GreyCloudConfig, is_gemini_4
from .auth import create_client, get_credentials

logger = logging.getLogger(__name__)

# GenerateContentConfig fields that are top-level GenerateContentRequest
# fields in the Vertex REST schema (not part of generationConfig).
_REQUEST_LEVEL_FIELDS = {
    "systemInstruction": "systemInstruction",
    "safetySettings": "safetySettings",
    "tools": "tools",
    "toolConfig": "toolConfig",
    "cachedContent": "cachedContent",
    "modelArmorConfig": "modelArmorConfig",
}

# Client-side SDK options with no REST equivalent, plus labels (Vertex batch
# rejects numeric string label values, so they are never forwarded).
_SDK_ONLY_FIELDS = {
    "httpOptions",
    "automaticFunctionCalling",
    "automaticContinuation",
    "shouldReturnHttpResponse",
    "labels",
}


def _to_jsonable(value: Any) -> Any:
    """Convert SDK pydantic objects (and containers of them) to REST JSON.

    Uses the SDK's own camelCase aliases and base64 bytes encoding, so
    ``FileData``, ``InlineData``, ``FunctionCall``, ``Schema``,
    ``SafetySetting``, ``Tool`` ... serialize the way the REST API expects.
    """
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "value") and not isinstance(value, (str, int, float, bool)):
        return value.value  # enums
    return value


def _system_instruction_to_content(sys_instr: Any) -> Optional[Dict[str, Any]]:
    """Normalize any accepted system_instruction shape to a REST Content."""
    if not sys_instr:
        return None
    sys_instr = _to_jsonable(sys_instr)
    if isinstance(sys_instr, str):
        parts = [{"text": sys_instr}]
    elif isinstance(sys_instr, dict):
        if "parts" in sys_instr:
            return {
                "role": sys_instr.get("role") or "user",
                "parts": sys_instr["parts"],
            }
        parts = [sys_instr]
    elif isinstance(sys_instr, list):
        parts = [{"text": p} if isinstance(p, str) else p for p in sys_instr]
    else:
        return None
    return {"role": "user", "parts": parts} if parts else None


def _content_to_jsonable(content: Any) -> Any:
    """Serialize one request content (Content, dict, or str) for JSONL."""
    if isinstance(content, str):
        return {"role": "user", "parts": [{"text": content}]}
    return _to_jsonable(content)


def _unique_suffix() -> str:
    """Timestamp plus a random component, unique across same-second calls."""
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:12]}"


def _location_from_job_name(job_name: Optional[str]) -> Optional[str]:
    """Extract ``{location}`` from ``projects/p/locations/{location}/...``."""
    if not job_name:
        return None
    parts = job_name.split("/")
    try:
        return parts[parts.index("locations") + 1] or None
    except (ValueError, IndexError):
        return None


class GreyCloudBatch:
    """Batch processing client for Vertex AI"""

    # monitor_batch_job gives up after this many poll rounds in a row in which
    # no location returned the job.
    MAX_CONSECUTIVE_POLL_FAILURES = 5

    def __init__(self, config: Optional[GreyCloudConfig] = None):
        """
        Initialize batch processing client

        Args:
            config: GreyCloudConfig instance. If None, creates a new one with defaults.
        """
        self.config = config or GreyCloudConfig()
        self._client: Optional[genai.Client] = None
        self._batch_client: Optional[genai.Client] = None
        self._storage_client: Optional[storage.Client] = None

    @property
    def client(self) -> genai.Client:
        """Get the authenticated client"""
        if self._client is None:
            self._client = create_client(
                project_id=self.config.project_id,
                location=self.config.location,
                sa_email=self.config.sa_email,
                use_api_key=self.config.use_api_key,
                api_key_file=self.config.api_key_file,
                endpoint=self.config.endpoint,
                api_version=self.config.api_version,
                auto_reauth=self.config.auto_reauth,
                request_timeout=self.config.request_timeout,
            )
        return self._client

    @property
    def batch_client(self) -> genai.Client:
        """Get batch client (uses global location)"""
        if self._batch_client is None:
            self._batch_client = create_client(
                project_id=self.config.project_id,
                location=self.config.batch_location,  # Batch jobs require global
                sa_email=self.config.sa_email,
                use_api_key=self.config.use_api_key,
                api_key_file=self.config.api_key_file,
                endpoint=self.config.endpoint,
                api_version=self.config.api_version,
                auto_reauth=self.config.auto_reauth,
                request_timeout=self.config.request_timeout,
            )
        return self._batch_client

    @property
    def storage_client(self) -> storage.Client:
        """Get GCS storage client"""
        if not GCS_AVAILABLE:
            raise ImportError(
                "google-cloud-storage is required for batch mode. Install it with: pip install google-cloud-storage"
            )

        if self._storage_client is None:
            if self.config.use_api_key:
                # API keys do not authenticate GCS; use ambient credentials.
                self._storage_client = storage.Client(project=self.config.project_id)
            else:
                self._storage_client = storage.Client(
                    project=self.config.project_id,
                    credentials=self._resolve_credentials(),
                )

        return self._storage_client

    def _resolve_credentials(self):
        """google-auth credentials GreyCloud resolved for this config.

        Reuses the credentials inside the genai client (so SA impersonation
        and the gcloud fallback apply to GCS too) and resolves them directly
        if the SDK does not expose them. Before 0.6.0 this read
        ``genai.Client._credentials``, which in google-genai 2.34 is not the
        google-auth credentials, so GCS silently fell back to plain ADC.
        """
        api_client = getattr(self.client, "_api_client", None)
        credentials = getattr(api_client, "_credentials", None)
        if credentials is None:
            credentials = get_credentials(
                project_id=self.config.project_id,
                sa_email=self.config.sa_email,
                use_api_key=False,
                api_key_file=self.config.api_key_file,
                auto_reauth=self.config.auto_reauth,
            )
        return credentials

    def upload_file_to_gcs(
        self,
        file_path: Union[str, Path],
        blob_name: Optional[str] = None,
        bucket_name: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> str:
        """
        Upload a file to GCS

        Args:
            file_path: Path to file to upload
            blob_name: GCS blob name (defaults to filename)
            bucket_name: GCS bucket name (defaults to config.gcs_bucket)
            content_type: Content type (auto-detected if not provided)

        Returns:
            str: GCS URI (gs://bucket/blob)
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        bucket_name = bucket_name or self.config.gcs_bucket
        if not bucket_name:
            raise ValueError("bucket_name must be provided or set in config.gcs_bucket")

        if blob_name is None:
            blob_name = file_path.name

        # Auto-detect content type
        if content_type is None:
            import mimetypes

            content_type, _ = mimetypes.guess_type(str(file_path))
            if content_type is None:
                content_type = "application/octet-stream"

        # Upload file
        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_name)

        with open(file_path, "rb") as f:
            blob.upload_from_file(f, content_type=content_type)

        gcs_uri = f"gs://{bucket_name}/{blob_name}"
        return gcs_uri

    def upload_string_to_gcs(
        self,
        content: str,
        blob_name: str,
        bucket_name: Optional[str] = None,
        content_type: str = "text/plain",
    ) -> str:
        """
        Upload string content to GCS

        Args:
            content: String content to upload
            blob_name: GCS blob name
            bucket_name: GCS bucket name (defaults to config.gcs_bucket)
            content_type: Content type

        Returns:
            str: GCS URI (gs://bucket/blob)
        """
        bucket_name = bucket_name or self.config.gcs_bucket
        if not bucket_name:
            raise ValueError("bucket_name must be provided or set in config.gcs_bucket")

        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_name)
        blob.upload_from_string(content, content_type=content_type)

        gcs_uri = f"gs://{bucket_name}/{blob_name}"
        return gcs_uri

    def upload_files_to_gcs(
        self,
        files: List[Dict[str, Any]],
        bucket_name: Optional[str] = None,
        prefix: str = "batch_files",
    ) -> Dict[str, str]:
        """
        Upload multiple files to GCS

        Args:
            files: List of file dicts with 'name' and 'content' keys
            bucket_name: GCS bucket name (defaults to config.gcs_bucket)
            prefix: GCS prefix for uploaded files

        Returns:
            Dict mapping filename to GCS URI
        """
        bucket_name = bucket_name or self.config.gcs_bucket
        if not bucket_name:
            raise ValueError("bucket_name must be provided or set in config.gcs_bucket")

        file_uris = {}
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for file_data in files:
            filename = file_data.get("name", f"file_{len(file_uris)}")
            content = file_data.get("content", "")

            # Determine content type
            import mimetypes

            content_type, _ = mimetypes.guess_type(filename)
            if content_type is None:
                content_type = "text/plain"

            blob_name = f"{prefix}/{timestamp}/{filename}"
            gcs_uri = self.upload_string_to_gcs(
                content=content,
                blob_name=blob_name,
                bucket_name=bucket_name,
                content_type=content_type,
            )

            file_uris[filename] = gcs_uri

        return file_uris

    def upload_batch_requests_to_gcs(
        self,
        batch_requests: List[types.InlinedRequest],
        bucket_name: Optional[str] = None,
        model: Optional[str] = None,
    ) -> str:
        """
        Upload batch requests to GCS in JSONL format

        Args:
            batch_requests: List of InlinedRequest objects
            bucket_name: GCS bucket name (defaults to config.batch_gcs_bucket)
            model: Job-level model name, used for sanitization when a request
                does not carry its own ``model`` (the usual case for
                ``create_batch_job``). When both the request and this argument
                are empty, ``config.model`` is used, so direct uploads get the
                same Gemini 4 sanitization as ``create_batch_job``

        Returns:
            str: GCS URI of uploaded JSONL file
        """
        bucket_name = bucket_name or self.config.batch_gcs_bucket
        if not bucket_name:
            raise ValueError(
                "bucket_name must be provided or set in config.batch_gcs_bucket"
            )

        blob_name = f"batch_requests/batch_{_unique_suffix()}.jsonl"

        # Vertex AI batch uses the REST GenerateContentRequest schema:
        #   contents, generationConfig, systemInstruction, safetySettings,
        #   tools, toolConfig, cachedContent — camelCase field names.
        jsonl_lines = [
            json.dumps({"request": self._serialize_batch_request(request, model)})
            for request in batch_requests
        ]
        # NOTE: InlinedRequest.metadata / config.labels are NOT forwarded.
        # Vertex batch's GenerateContentRequest.labels field rejects numeric
        # string values (parses them as integers, then fails proto validation).
        # Use prompt-embedded ID tags (e.g. [SLICE_ID:...]) for request matching.

        jsonl_text = "\n".join(jsonl_lines)

        # Upload to GCS
        gcs_uri = self.upload_string_to_gcs(
            content=jsonl_text,
            blob_name=blob_name,
            bucket_name=bucket_name,
            content_type="application/jsonl",
        )

        return gcs_uri

    def _serialize_batch_request(
        self, request: types.InlinedRequest, job_model: Optional[str] = None
    ) -> Dict[str, Any]:
        """Serialize one InlinedRequest to a REST GenerateContentRequest dict.

        Every part type (text, inline_data, file_data, function calls and
        responses, ...) and every GenerateContentConfig field is serialized
        through the SDK's own camelCase JSON form. Request-level fields
        (systemInstruction, safetySettings, tools, toolConfig, cachedContent)
        are lifted out of generationConfig; client-only SDK options and
        labels are dropped. The config-level max_output_tokens and thinking
        settings (with the Gemini 4 defaults) fill in whatever the request
        leaves unset, exactly as the online clients do.
        """
        # The job runs on the job-level model, so sanitize for it; a
        # per-request model only matters for direct uploads with no job model.
        effective_model = job_model or request.model or self.config.model
        if job_model and request.model and request.model != job_model:
            logger.warning(
                "Batch request model %r differs from the job model %r; the "
                "job model is used for the whole job.",
                request.model,
                job_model,
            )
        gemini_4 = is_gemini_4(effective_model or "")

        request_inner: Dict[str, Any] = {}
        if request.model:
            request_inner["model"] = request.model
        request_inner["contents"] = [
            _content_to_jsonable(c) for c in (request.contents or [])
        ]

        gen_config: Dict[str, Any] = {}
        cfg = request.config
        if cfg is not None:
            if isinstance(cfg, dict):
                # A dict config is a raw generationConfig (historical
                # contract); SDK objects inside it are still serialized.
                gen_config = _to_jsonable(dict(cfg))
            else:
                dumped = _to_jsonable(cfg)
                for key in list(dumped):
                    if key in _SDK_ONLY_FIELDS:
                        dumped.pop(key)
                    elif key in _REQUEST_LEVEL_FIELDS:
                        value = dumped.pop(key)
                        if key == "systemInstruction":
                            value = _system_instruction_to_content(value)
                        if key == "cachedContent" and gemini_4 and value:
                            raise ValueError(
                                f"Model {effective_model} does not support explicit "
                                "cached_content. Gemini 4 models rely entirely on automatic "
                                "implicit durable caching in Vertex AI."
                            )
                        if value not in (None, [], {}):
                            request_inner[_REQUEST_LEVEL_FIELDS[key]] = value
                gen_config = dumped

        self._apply_config_defaults(gen_config, gemini_4)
        self._sanitize_generation_config(gen_config, gemini_4, effective_model)
        if gen_config:
            request_inner["generationConfig"] = gen_config
        return request_inner

    def _apply_config_defaults(
        self, gen_config: Dict[str, Any], gemini_4: bool
    ) -> None:
        """Fill config-level output/thinking settings the request left unset."""

        def _has(d: Dict[str, Any], camel: str, snake: str) -> bool:
            return d.get(camel) is not None or d.get(snake) is not None

        if not _has(gen_config, "maxOutputTokens", "max_output_tokens"):
            if self.config.max_output_tokens is not None:
                gen_config["maxOutputTokens"] = self.config.max_output_tokens

        tc_key = next(
            (k for k in ("thinkingConfig", "thinking_config") if k in gen_config),
            None,
        )
        existing = gen_config.get(tc_key) if tc_key else None
        tc: Dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}

        if gemini_4:
            if not _has(tc, "thinkingLevel", "thinking_level"):
                tc["thinkingLevel"] = self.config.thinking_level or "MEDIUM"
            if not _has(tc, "includeThoughts", "include_thoughts"):
                tc["includeThoughts"] = (
                    True
                    if self.config.include_thoughts is None
                    else self.config.include_thoughts
                )
            gen_config[tc_key or "thinkingConfig"] = tc
        elif tc_key is None and self.config.thinking_level:
            tc = {"thinkingLevel": self.config.thinking_level}
            if self.config.include_thoughts is not None:
                tc["includeThoughts"] = self.config.include_thoughts
            gen_config["thinkingConfig"] = tc

    @staticmethod
    def _sanitize_generation_config(
        cfg_dict: Dict[str, Any], gemini_4: bool, effective_model: Optional[str]
    ) -> None:
        """Apply the Gemini 4 parameter rules to a generationConfig dict."""
        if not gemini_4:
            return
        for key in ("cachedContent", "cached_content"):
            if cfg_dict.pop(key, None):
                raise ValueError(
                    f"Model {effective_model} does not support explicit "
                    "cached_content. Gemini 4 models rely entirely on automatic "
                    "implicit durable caching in Vertex AI."
                )
        for key in (
            "temperature",
            "topP",
            "top_p",
            "topK",
            "top_k",
            "frequencyPenalty",
            "frequency_penalty",
            "presencePenalty",
            "presence_penalty",
        ):
            cfg_dict.pop(key, None)
        for tc_key in ("thinkingConfig", "thinking_config"):
            if tc_key not in cfg_dict or not isinstance(cfg_dict[tc_key], dict):
                continue
            tc = dict(cfg_dict[tc_key])
            if (
                tc.get("thinkingBudget") is not None
                or tc.get("thinking_budget") is not None
            ):
                raise ValueError(
                    "Gemini 4 does not support thinking_budget; "
                    "use thinkingLevel instead."
                )
            for level_key in ("thinkingLevel", "thinking_level"):
                level = tc.get(level_key)
                if level is None:
                    continue
                # Same validation/normalization as the client builders: enum
                # values resolve via .value, MINIMAL is rejected, and only
                # LOW/MEDIUM/HIGH survive (uppercased, caller's key spelling).
                if hasattr(level, "value"):
                    level = level.value
                level_str = str(level).upper()
                if level_str == "MINIMAL":
                    raise ValueError(
                        "Gemini 4 does not support thinking_level='MINIMAL'; "
                        "choose from LOW, MEDIUM, HIGH."
                    )
                if level_str not in ("LOW", "MEDIUM", "HIGH"):
                    raise ValueError(
                        f"Invalid thinking_level '{level_str}' for Gemini 4; "
                        "choose from LOW, MEDIUM, HIGH."
                    )
                tc[level_key] = level_str
            cfg_dict[tc_key] = tc

    def create_batch_job(
        self,
        batch_requests: List[types.InlinedRequest],
        model: Optional[str] = None,
        bucket_name: Optional[str] = None,
        results_prefix: Optional[str] = None,
    ) -> types.BatchJob:
        """
        Create a batch job

        Args:
            batch_requests: List of InlinedRequest objects
            model: Model name (defaults to config.model)
            bucket_name: GCS bucket name for batch I/O
            results_prefix: Prefix for results in GCS (defaults to batch_results/timestamp)

        Returns:
            BatchJob object
        """
        model_name = model or self.config.model
        bucket_name = bucket_name or self.config.batch_gcs_bucket

        # Upload batch requests to GCS
        gcs_uri = self.upload_batch_requests_to_gcs(
            batch_requests, bucket_name, model=model_name
        )

        # Create results destination
        if results_prefix is None:
            # Unique per job: two jobs created in the same second must not
            # share (and overwrite / cross-read) one results prefix.
            results_prefix = f"batch_results/results_{_unique_suffix()}"

        results_gcs_uri = f"gs://{bucket_name}/{results_prefix}"

        # Try different model formats
        model_formats_to_try = [
            f"publishers/google/models/{model_name}",  # Full publisher path
            model_name,  # Short name
        ]

        batch_job = None
        last_error = None

        for model_format in model_formats_to_try:
            try:
                batch_job = self.batch_client.batches.create(
                    model=model_format,
                    src=types.BatchJobSource(
                        gcs_uri=[gcs_uri],
                        format="jsonl",
                    ),
                    config=types.CreateBatchJobConfig(
                        dest=types.BatchJobDestination(
                            gcs_uri=results_gcs_uri,
                            format="jsonl",
                        )
                    ),
                )
                break
            except Exception as e:
                last_error = e
                continue

        if batch_job is None:
            raise RuntimeError(
                f"Could not create batch job with any model format. Last error: {last_error}"
            )

        return batch_job

    def monitor_batch_job(
        self,
        batch_job: types.BatchJob,
        poll_interval: Optional[int] = None,
        callback: Optional[callable] = None,
    ) -> types.BatchJob:
        """
        Monitor batch job until completion

        Args:
            batch_job: BatchJob object to monitor
            poll_interval: Polling interval in seconds (defaults to config.batch_poll_interval)
            callback: Optional callback function called on each poll with (batch_job, state)

        Returns:
            Updated BatchJob object
        """
        poll_interval = poll_interval or self.config.batch_poll_interval
        job_name = batch_job.name
        last_state = batch_job.state

        # Poll the location the job lives in (parsed from its resource name)
        # first, then the historical fallbacks; deduplicated, in order.
        monitor_locations: List[str] = []
        for location in (
            _location_from_job_name(job_name),
            self.config.batch_location,
            "global",
            "us-central1",
            self.config.location,
        ):
            if location and location not in monitor_locations:
                monitor_locations.append(location)

        monitor_clients: Dict[str, genai.Client] = {}
        consecutive_failures = 0
        last_error: Optional[BaseException] = None

        while True:
            time.sleep(poll_interval)

            batch_job_updated = None
            for location in monitor_locations:
                try:
                    monitor_client = monitor_clients.get(location)
                    if monitor_client is None:
                        monitor_client = create_client(
                            project_id=self.config.project_id,
                            location=location,
                            sa_email=self.config.sa_email,
                            use_api_key=self.config.use_api_key,
                            api_key_file=self.config.api_key_file,
                            endpoint=self.config.endpoint,
                            api_version=self.config.api_version,
                            auto_reauth=self.config.auto_reauth,
                            request_timeout=self.config.request_timeout,
                        )
                        monitor_clients[location] = monitor_client
                    batch_job_updated = monitor_client.batches.get(name=job_name)
                    # Found it: poll only this location from now on.
                    monitor_locations = [location]
                    break
                except Exception as e:
                    last_error = e
                    continue

            if batch_job_updated is None:
                # One failed round is usually transient (network blip, 503):
                # keep polling, and give up only after several in a row.
                consecutive_failures += 1
                if consecutive_failures >= self.MAX_CONSECUTIVE_POLL_FAILURES:
                    raise RuntimeError(
                        f"Could not retrieve batch job {job_name} after "
                        f"{consecutive_failures} consecutive poll rounds "
                        f"(locations tried: {', '.join(monitor_locations)}). "
                        f"Last error: {last_error}"
                    ) from last_error
                logger.warning(
                    "Polling batch job %s failed (%d/%d): %s",
                    job_name,
                    consecutive_failures,
                    self.MAX_CONSECUTIVE_POLL_FAILURES,
                    last_error,
                )
                continue
            consecutive_failures = 0

            batch_job = batch_job_updated
            current_state = batch_job.state

            if current_state != last_state:
                last_state = current_state
                if callback:
                    callback(batch_job, current_state)

            if batch_job.done:
                if batch_job.error:
                    raise RuntimeError(f"Batch job failed: {batch_job.error}")
                break

        return batch_job

    def download_batch_results(
        self,
        batch_job: types.BatchJob,
        output_file: Union[str, Path],
        bucket_name: Optional[str] = None,
    ) -> Path:
        """
        Download batch job results from GCS

        Args:
            batch_job: Completed BatchJob object
            output_file: Path to save results
            bucket_name: GCS bucket name (defaults to config.batch_gcs_bucket)

        Returns:
            Path to downloaded file
        """
        output_file = Path(output_file)
        bucket_name = bucket_name or self.config.batch_gcs_bucket

        # Get destination from batch job
        dest = batch_job.dest
        if not dest:
            raise ValueError("Batch job has no destination configured")

        gcs_uri = getattr(dest, "gcs_uri", None) or getattr(dest, "gcsUri", None)
        if not gcs_uri:
            raise ValueError("Batch job destination has no GCS URI")

        # Parse GCS URI
        if not gcs_uri.startswith("gs://"):
            raise ValueError(f"Invalid GCS URI: {gcs_uri}")

        gcs_path = gcs_uri.replace("gs://", "")
        bucket_name_from_uri, prefix = gcs_path.split("/", 1)

        # Use bucket_name from URI if not provided
        if bucket_name is None:
            bucket_name = bucket_name_from_uri

        # The GCS URI is a directory, find the actual results file
        # Format: {prefix}/prediction-model-{timestamp}/predictions.jsonl
        bucket = self.storage_client.bucket(bucket_name)

        # List blobs under the job's own output *directory*: the trailing
        # slash keeps "results_X" from also matching "results_X2/...".
        dir_prefix = prefix.rstrip("/") + "/"
        blobs = list(bucket.list_blobs(prefix=dir_prefix))

        # Vertex writes {dest}/prediction-model-{timestamp}/predictions.jsonl.
        # If a destination was reused by several jobs, take the newest output
        # directory (timestamps sort lexicographically) and say so.
        candidates = sorted(
            (b for b in blobs if b.name.endswith("predictions.jsonl")),
            key=lambda b: b.name,
        )
        predictions_blob = candidates[-1] if candidates else None
        if len(candidates) > 1:
            logger.warning(
                "Found %d predictions.jsonl files under %s; using the newest "
                "(%s). Use a unique results_prefix per job.",
                len(candidates),
                gcs_uri,
                candidates[-1].name,
            )

        if predictions_blob is None:
            raise FileNotFoundError(
                f"predictions.jsonl not found in {gcs_uri}. "
                f"The batch job may have completed but results are still being written."
            )

        # Download the file
        predictions_blob.download_to_filename(str(output_file))

        return output_file
