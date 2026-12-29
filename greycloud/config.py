"""
Configuration class for GreyCloud module
"""

import os
import re
from typing import Optional, List, Dict, Any, Callable, Tuple
from dataclasses import dataclass, field

# Match a model name: the family/codename must start the final path segment
# and be followed by a separator or the end of the string. An unanchored
# search over the whole string would classify e.g.
# "projects/acme-carbon/..." or a tuned endpoint id containing "argon" as
# Gemini 4 and silently strip parameters that model supports.
_GEMINI_4_PATTERN = re.compile(r"^(?:gemini-4|argon|carbon)(?:$|[-._])", re.IGNORECASE)


def is_gemini_4(model: str) -> bool:
    """Return True if model is a Gemini 4 family model."""
    if not model or not isinstance(model, str):
        return False
    # Resource paths may carry the model in their final segment; anything
    # earlier in the path (project, location, endpoint id) is not the model.
    name = model.strip().rstrip("/").rsplit("/", 1)[-1]
    return bool(_GEMINI_4_PATTERN.search(name))


# Models Google documents as accepting thinking level XHIGH on Vertex.
_XHIGH_PATTERN = re.compile(r"^gemini-4-(?:hydrogen|neon)(?:$|[-._])", re.IGNORECASE)


def gemini_4_thinking_levels(model: Optional[str]) -> Tuple[str, ...]:
    """Thinking levels a Gemini 4 model accepts on Vertex AI."""
    name = (model or "").strip().rstrip("/").rsplit("/", 1)[-1]
    if _XHIGH_PATTERN.match(name):
        return ("LOW", "MEDIUM", "HIGH", "XHIGH")
    return ("LOW", "MEDIUM", "HIGH")


def content_text_chars(contents: Any) -> int:
    """Total characters of text parts in ``contents``, for token estimates.

    Tolerates every shape the SDK accepts: ``types.Content`` (including
    ``parts=None``), REST-style dicts (``{"role": ..., "parts": [{"text":
    ...}]}``), plain strings, and a single item instead of a list. Never
    raises — it backs the token-count fallbacks.
    """
    if contents is None:
        return 0
    if isinstance(contents, (str, dict)) or not isinstance(contents, (list, tuple)):
        contents = [contents]
    total = 0
    for content in contents:
        if isinstance(content, str):
            total += len(content)
            continue
        if isinstance(content, dict):
            parts = content.get("parts")
        else:
            parts = getattr(content, "parts", None)
            if parts is None and isinstance(getattr(content, "text", None), str):
                # A bare Part passed in place of a Content.
                parts = [content]
        for part in parts or []:
            text: Any
            if isinstance(part, str):
                text = part
            elif isinstance(part, dict):
                text = part.get("text")
            else:
                text = getattr(part, "text", None)
            if isinstance(text, str):
                total += len(text)
    return total


def _env_bool(name: str) -> bool:
    """Read an opt-in boolean environment variable.

    Shared by the env-driven bool flags so their acceptance semantics
    (``1``/``true``/``yes``, case-insensitive) stay in sync.
    """
    return os.environ.get(name, "").lower() in ("1", "true", "yes")


@dataclass
class GreyCloudConfig:
    """Configuration for GreyCloud client"""

    # Project and location
    project_id: str = field(
        default_factory=lambda: os.environ.get(
            "PROJECT_ID", os.environ.get("GCP_PROJECT", "")
        )
    )
    # Defaults to "global" (Vertex AI's global endpoint, which Google
    # recommends for Gemini unless you need data residency). Set LOCATION / GCP_LOCATION, or pass location=, for
    # regional data residency — and note that model availability is
    # regional: a model not served in LOCATION returns 404 NOT_FOUND.
    # (Before 0.6.0 the default was "us-east4", left over from one app.)
    location: str = field(
        default_factory=lambda: os.environ.get(
            "LOCATION", os.environ.get("GCP_LOCATION", "global")
        )
    )

    # Authentication
    use_api_key: bool = field(default_factory=lambda: _env_bool("USE_API_KEY"))
    api_key_file: str = field(
        default_factory=lambda: os.environ.get("API_KEY_FILE", "GOOGLE_CLOUD_API_KEY")
    )
    sa_email: Optional[str] = field(
        default_factory=lambda: os.environ.get("SA_EMAIL", None)
    )
    # Opt-in only: never spawn interactive `gcloud auth application-default
    # login` (browser popup) unless explicitly requested via AUTO_REAUTH env
    # var or auto_reauth=True. Always off under pytest.
    auto_reauth: bool = field(default_factory=lambda: _env_bool("AUTO_REAUTH"))

    # Caller-supplied credentials: a zero-argument callable returning
    # google-auth credentials, e.g.
    #     lambda: service_account.Credentials.from_service_account_file(path)
    # Used by every client (generation, grounding, batch, storage, cache) and
    # called again when credentials must be renewed, so read the key inside
    # the callable. May be called from worker threads. The credentials it
    # returns are the only identity used: no ADC, impersonation or gcloud.
    # Hidden from repr: a partial's repr would show its arguments.
    credentials_provider: Optional[Callable[[], Any]] = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    # Model configuration
    # Default to a generally available Gemini 3 flash model.
    # You can override this per-request when calling GreyCloudClient.
    model: str = "gemini-3.8-flash"
    endpoint: str = "https://aiplatform.googleapis.com"
    api_version: str = "v1beta1"
    # New in 0.5.0 and inserted mid-sequence: keyword-only so a pre-0.5
    # all-positional construction keeps its 0.4.3 field mapping.
    request_timeout: int = field(default=1200, kw_only=True)
    # google-genai (>= 2.34) defaults to *automatic continuation*: when a
    # response ends with finish_reason CONTINUATION the SDK silently re-sends
    # the request with the continuation token, so one GreyCloud call can
    # become N HTTP requests (each with its own request_timeout, each billed,
    # each outside the async rate limiter's accounting, and a retry restarts
    # from the first hop). GreyCloud turns it off by default so one call is
    # one request; a CONTINUATION response is returned as-is (and logged) and
    # can be resumed with ``continuation_token=``. Set True to opt back in,
    # or pass ``automatic_continuation=`` per call.
    automatic_continuation: bool = field(default=False, kw_only=True)

    # Generation parameters
    temperature: float = 1.0
    top_p: float = 0.95
    # When None, no seed is sent and the model behaves stochastically.
    # Set an explicit integer here to make outputs more repeatable.
    seed: Optional[int] = None
    max_output_tokens: int = 65535

    # Safety settings
    # When None, Vertex AI's defaults are used.
    # To explicitly control safety, pass a list of dicts or SafetySetting objects.
    safety_settings: Optional[List[Dict[str, Any]]] = None

    # System instruction
    system_instruction: Optional[str] = None

    # Tools configuration
    vertex_ai_search_datastore: Optional[str] = field(
        default_factory=lambda: os.environ.get("VERTEX_AI_SEARCH_DATASTORE", None)
    )
    use_vertex_ai_search: bool = False
    # Grounding: "inject" (default) runs the Discovery Engine search in GreyCloud and
    # injects results into the prompt. "tool" keeps the legacy tools.retrieval.
    grounding_mode: str = "inject"  # "inject" | "tool"
    # Skip-guard threshold: when > 0, inject-mode
    # grounding skips the Discovery Engine search when the effective query
    # (per-call grounding_query if given, else the last user message) is
    # shorter than this many characters. 0 (default) preserves current
    # behavior — conversational turns like "thanks" then still trigger a search.
    min_grounding_query_chars: int = 0
    # Opt-in extractive answers: when True, the
    # :search request includes extractiveContentSpec to get paragraph-scale
    # passages. False (default) sends the snippets-only payload, which every
    # datastore type accepts — datastores built with chunking config reject
    # extractiveContentSpec with HTTP 400, so this is the caller's opt-in,
    # not a library default (0.3.12 first sent it unconditionally and broke
    # every chunked datastore).
    extractive_content_spec: bool = False

    # Thinking config
    # "LOW", "MEDIUM" or "HIGH" (plus "XHIGH" where the model has it). When None:
    #   * non-Gemini-4 models: no thinking config is sent (server default);
    #   * Gemini 4 models: GreyCloud sends thinking_level=MEDIUM, which
    #     overrides any per-model server default (some Gemini 4 SKUs default
    #     to HIGH server-side). Set this, or pass thinking_level= per call,
    #     to choose the level explicitly.
    thinking_level: Optional[str] = None  # None, "LOW", "MEDIUM", "HIGH"
    # None (default) sends no include_thoughts field on non-Gemini-4 models
    # (0.4.x behavior). Gemini 4 builders resolve None to True (the 0.5.0
    # G4 default). Explicit True/False is forwarded on every model.
    # New in 0.5.0 and inserted mid-sequence: keyword-only so a pre-0.5
    # all-positional construction keeps its 0.4.3 field mapping.
    include_thoughts: Optional[bool] = field(default=None, kw_only=True)

    # Batch processing
    # Buckets must now be configured explicitly when batch/GCS helpers are used.
    batch_gcs_bucket: Optional[str] = field(
        default_factory=lambda: os.environ.get("BATCH_GCS_BUCKET", None)
    )
    batch_location: str = "global"  # Batch jobs require global location
    batch_poll_interval: int = 30

    # File upload
    gcs_bucket: Optional[str] = None

    def __post_init__(self):
        """Validate and set defaults after initialization"""
        if not self.project_id:
            # Try to get from gcloud config as a convenience for local development.
            import subprocess

            try:
                result = subprocess.run(
                    ["gcloud", "config", "get-value", "project"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if (
                    result.returncode == 0
                    and result.stdout.strip()
                    and result.stdout.strip() != "(unset)"
                ):
                    self.project_id = result.stdout.strip()
            except (subprocess.CalledProcessError, FileNotFoundError):
                pass

        if not self.project_id:
            raise ValueError(
                "PROJECT_ID or GCP_PROJECT environment variable must be set, or gcloud must be configured.\n"
                "Example: export PROJECT_ID=your-project-id\n"
                "Or run: gcloud config set project your-project-id"
            )

        if self.grounding_mode not in ("inject", "tool"):
            raise ValueError("grounding_mode must be 'inject' or 'tool'")

        if self.min_grounding_query_chars < 0:
            raise ValueError("min_grounding_query_chars must be >= 0")

        if not isinstance(self.request_timeout, int) or isinstance(
            self.request_timeout, bool
        ):
            raise TypeError(
                f"request_timeout must be an int; got {type(self.request_timeout).__name__}"
            )

        if self.request_timeout < 1:
            raise ValueError("request_timeout must be >= 1")

        # Strict bool checks: a truthy non-bool (e.g. the string "false") is
        # dangerous in both directions — it would silently opt every search
        # into extractiveContentSpec (400 on chunking-config datastores), or
        # silently enable interactive browser re-login while the caller
        # believes the flag is off.
        for bool_field in (
            "extractive_content_spec",
            "use_api_key",
            "auto_reauth",
            "automatic_continuation",
        ):
            value = getattr(self, bool_field)
            if not isinstance(value, bool):
                raise TypeError(
                    f"{bool_field} must be a bool; got {type(value).__name__}"
                )
        if self.credentials_provider is not None:
            if not callable(self.credentials_provider):
                # Name the type only: the value could be a key.
                raise TypeError(
                    "credentials_provider must be a callable returning "
                    "google-auth credentials; got "
                    f"{type(self.credentials_provider).__name__}"
                )
            if self.use_api_key:
                raise ValueError(
                    "credentials_provider and use_api_key=True are mutually "
                    "exclusive (is USE_API_KEY set in the environment?)"
                )
            if self.sa_email:
                raise ValueError(
                    "credentials_provider and sa_email are mutually exclusive: "
                    "provided credentials are used as they are, without "
                    "impersonation. Pass sa_email=None if SA_EMAIL is set in "
                    "the environment."
                )

        # include_thoughts is tri-state: None means "unset" (non-G4 sends no
        # field; G4 resolves to True), True/False must still be a real bool.
        include_thoughts_value = getattr(self, "include_thoughts")
        if include_thoughts_value is not None and not isinstance(
            include_thoughts_value, bool
        ):
            raise TypeError(
                f"include_thoughts must be a bool or None; got "
                f"{type(include_thoughts_value).__name__}"
            )
