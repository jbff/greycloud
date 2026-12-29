## GreyCloud

A comprehensive, configurable Python package for interacting with Google's Vertex AI and GenAI services (Gemini), including authentication, content generation, batch processing, token counting, and file management.

GreyCloud wraps the lower-level `google-genai` client with:

- **Unified authentication** (API key or OAuth + optional service account impersonation)
- **Resilient content generation** with automatic retry and re-authentication
- **Config-driven client setup** via a single `GreyCloudConfig` dataclass
- **Context caching** for 75-90% cost savings on repeated queries
- **Optional Vertex AI Search tools** for retrieval-augmented generation
- **Batch helpers** for large offline jobs and GCS integration

---

## 1. What GreyCloud Does

GreyCloud provides five main building blocks:

- `GreyCloudConfig` – configuration object populated from environment variables or code
- `GreyCloudClient` – high-level client for content generation, streaming, token counting, and retries
- `GreyCloudAsyncClient` – the same for async code, with RPM, TPM and concurrency limits
- `GreyCloudCache` – context caching for cost-efficient repeated queries on the same content
- `GreyCloudBatch` – helper for batch jobs and GCS-backed workflows

High-level capabilities:

- **Content generation** (streaming and non-streaming) with per-request overrides
- **Automatic retry** with exponential backoff and authentication-aware recovery
- **Context caching** with 75-90% cost savings on cached input tokens
- **Token counting** with graceful approximation fallback
- **Vertex AI Search integration** via a simple flag and datastore string
- **Batch processing** to upload files, create jobs, monitor, and download results

### Gemini 4 carbon coverage note

GreyCloud treats `gemini-4-argon` and `gemini-4-carbon` (GA 2026-11-10, sits
above argon) as one Gemini 4 family with the full request contract: parameter
sanitization, `thinking_level`-only configuration, thought streaming, and
implicit-cache-only guardrails all apply automatically. Capabilities carbon
offers that GreyCloud does **not** implement:

- **Long decodes beyond one response segment.** Carbon can produce up to
  ~1M output tokens via the Interactions API (`background: true`
  server-managed execution with a 24-hour cap, or foreground runs chaining
  segments with `continuation_token` / `previous_interaction_id`). GreyCloud
  generation is one request per call: `max_output_tokens` (default 65,535)
  is the per-call ceiling and `GreyCloudConfig.request_timeout` (default
  20 minutes, applied by every client) bounds that one request.
  - **Automatic continuation is off by default** (`automatic_continuation=False`,
    new in 0.6.0). `google-genai` otherwise re-sends a request
    whose response ends with `finish_reason=CONTINUATION` — streaming *and*
    non-streaming — turning one call into several billed requests that each
    get the full timeout and bypass the async rate limiter's accounting.
    With it off, a `CONTINUATION` response is returned as-is and logged at
    WARNING; resume by passing its `continuation_token=` on the next call,
    or set `automatic_continuation=True` (config or per call) to opt back in.
  - For Interactions, use the SDK directly through `client.client.interactions`
    (sync) or `client.client.aio.interactions` (async — the sync surface
    blocks the event loop). These bypass GreyCloud's retry, grounding and
    rate limiting.

---

## 2. Why Use GreyCloud Instead of `google-genai` Directly?

Using `google-genai` directly is flexible but verbose. GreyCloud focuses on **developer ergonomics** and **resilience**:

- **Unified auth helper**
  - One function (`create_client` / `GreyCloudClient`) that:
    - Uses Application Default Credentials when available
    - Optionally impersonates a service account when `sa_email` is set
    - Or uses only the credentials you supply (`credentials_provider`, see [§5.11](#511-supplying-your-own-credentials))
    - Falls back to `gcloud auth print-access-token` when needed
    - Supports API key authentication via a simple config flag
  - Clear error messages that point to:
    - `gcloud auth application-default login`
    - IAM role requirements for impersonation
  - **Changelog note (0.4.0):** `auto_reauth` now defaults to `False` (previously `True`) — a credential error no longer spawns the interactive `gcloud auth application-default login` browser flow unless you opt in via `auto_reauth=True` or `AUTO_REAUTH=1`. Non-interactive credential recovery still runs automatically on retry-time auth errors. Interactive login is additionally hard-blocked while running under pytest.
  - **Changelog note (0.4.3):** **The API endpoint now follows the configured location** (`auth.endpoint_for_location`): `global` keeps `https://aiplatform.googleapis.com`, multi-regions use `https://aiplatform.{loc}.rep.googleapis.com`, and real regions use `https://{region}-aiplatform.googleapis.com`. Pre-0.4.3 always sent model traffic to the global host regardless of `LOCATION`, silently defeating regional/multi-regional data residency (e.g. for `gemini-4-argon`, which serves `us`/`eu` via the rep hosts). An explicit non-default `GreyCloudConfig.endpoint` is still honored verbatim. Batch polling clients (global by design) are unaffected.
  - Interactive browser login is **opt-in**: GreyCloud never spawns
    `gcloud auth application-default login` unless you set
    `auto_reauth=True` (or export `AUTO_REAUTH=1`). Error messages always
    tell you when a manual login is needed.

- **Config normalization**
  - A single dataclass (`GreyCloudConfig`) encapsulates:
    - Project, location, endpoint, model. `location` defaults to `global`
      (from 0.6.0; previously `us-east4`). Set `LOCATION`/`GCP_LOCATION` or
      pass `location=` for regional data residency — and keep in mind that
      **model availability is regional**: a model that isn't served in your
      `LOCATION` returns `404 NOT_FOUND`, which GreyCloud surfaces
      immediately rather than retrying.
    - Auth choices (API key vs OAuth + SA impersonation)
    - Generation parameters (temperature, top_p, max_output_tokens, seed)
    - Safety settings
    - Thinking configuration (`thinking_level`: unset sends no thinking
      config on non-Gemini-4 models, but on **Gemini 4 an unset level is
      sent as `MEDIUM`**, overriding any per-model server default — pass
      `thinking_level="HIGH"` explicitly if that is what you want;
      `include_thoughts` is
      tri-state — unset sends no field on non-Gemini-4 models)
    - Per-request HTTP settings (`request_timeout`, `int >= 1`; new 0.5.0
      fields are keyword-only so pre-0.5 positional construction still maps)
    - Caller-supplied credentials (`credentials_provider`, keyword-only; see
      [§5.11](#511-supplying-your-own-credentials))
    - Vertex AI Search datastore + grounding mode (`"inject"` | `"tool"`)
    - Grounding skip threshold (`min_grounding_query_chars`)
    - Batch/GCS bucket settings

- **Resilient generation**
  - `GreyCloudClient.generate_with_retry(...)` (and the async twin):
    - Retries only transient failures: HTTP 408/429/5xx (not 504) and connection
      errors, with exponential backoff and jitter
    - Fails fast on everything a retry cannot fix — other 4xx (400, 403,
      404 for a model not served in your `LOCATION`, ...), request timeouts,
      and `ValueError`/`TypeError`-style errors — instead of burning
      `max_retries` backoffs (and grounding searches) first
    - Treats only real credential failures as auth errors (HTTP 401,
      google-auth `RefreshError`/`DefaultCredentialsError`): rebuilds the
      underlying `genai.Client`, after an opt-in interactive login when
      `auto_reauth=True`. `403 PERMISSION_DENIED` is not an auth error.

- **Vertex AI Search grounding**
  - Vertex AI Search is turned on with:
    - `use_vertex_ai_search=True`
    - `vertex_ai_search_datastore="projects/.../dataStores/..."`.
  - Grounding mode (`grounding_mode`, default `"inject"`):
    - `"inject"` (default): GreyCloud runs the Discovery Engine search itself with your existing credentials and injects the top results as an attributed `<grounding_sources>` block into the prompt. This works with **every** model version — the server-side `tools.retrieval` grounding silently returns zero chunks on Gemini 3.x (see §5.8).
    - `"tool"`: legacy behavior — GreyCloud constructs the `types.Tool(retrieval=...)` and wires it into calls (for model versions where it still works, e.g. gemini-2.5).
  - Per-call overrides on `generate_content` / `generate_content_stream` (both clients, and via `generate_with_retry`):
    - `grounding_query="..."` — search this string instead of the verbatim last user message (the last turn is often a workflow instruction, not content); the block is still injected into the last user message.
    - `grounding=False` — skip grounding entirely for this call (no search, no injection).
    - `on_grounding=callback` — invoked once per generate with the exact list of `GroundingSource` being injected (`[]` when the search ran but found nothing); not invoked when grounding is skipped entirely. Coroutine callbacks are awaited on the async client; callback exceptions are logged at WARNING and never propagate.
  - `min_grounding_query_chars` (default `0`): when > 0, inject-mode grounding skips the search when the effective query is shorter than this many characters.
  - `extractive_content_spec` (default `False`): when `True`, the `:search` request additionally asks for paragraph-scale extractive answers (`extractiveContentSpec: {maxExtractiveAnswerCount: 2}`); results prefer an extractive answer per source, falling back to the keyword snippet. **Opt-in** — datastores created with chunking config reject the field with HTTP 400, so the snippets-only default (accepted by every datastore type) is what 0.3.15+ sends unless you know your datastore supports extractive answers. If a chunking-config datastore rejects the request, the failure is logged at ERROR with a hint to disable the flag.

- **Batch utilities**
  - `GreyCloudBatch` wraps the more verbose raw batch APIs:
    - Handles JSONL creation
    - Manages GCS paths and result locations
    - Tries multiple model naming formats (`publishers/google/models/...` vs short name)

- **Sync vs async**
  - Same config (`GreyCloudConfig`) and same method names for sync and async.
  - Use `GreyCloudClient` for synchronous code; use `GreyCloudAsyncClient` for async/rate-limited usage.
  - The async client applies RPM, TPM, and concurrency limits via `VertexRateLimiter`; use it when you need to stay within quotas (e.g. in web backends).
  - API mapping:

    | Sync (`GreyCloudClient`) | Async (`GreyCloudAsyncClient`) |
    |--------------------------|---------------------------------|
    | `generate_content(...)` | `await generate_content(...)` |
    | `generate_content_stream(...)` | `async for x in generate_content_stream(...)` |
    | `generate_with_retry(..., streaming=False)` | `await generate_with_retry(...)` |
    | `generate_with_retry(..., streaming=True)` | `async for x in (await generate_with_retry(..., streaming=True))` |
    | `count_tokens(...)` | `await count_tokens(...)` |

  - For advanced use the underlying `genai.Client` is available as `.client` on both clients; rate-limited generation should go through the client’s methods, not raw `client.aio.models.*`.

---

## 3. Installation

### Basic Installation

```bash
pip install greycloud
```

### Development Installation

```bash
git clone https://github.com/jbff/greycloud.git
cd greycloud
pip install -e ".[dev]"
```

## 4. Quick Start: Basic Client and Single Call

```python
from greycloud import GreyCloudConfig, GreyCloudClient
from google.genai import types

# Create configuration (override defaults as needed)
config = GreyCloudConfig(
    project_id="your-project-id",
    location="us-central1",
    # Default model is a Gemini 3 flash model; you can override if desired.
    model="gemini-3.8-flash",
)

# Create client
client = GreyCloudClient(config)

# Generate content
contents = [
    types.Content(
        role="user",
        parts=[types.Part.from_text(text="Hello, how are you?")]
    )
]

response = client.generate_content(contents)
print(response.text)
```

---

## 5. Detailed Examples

### 5.1 Creating a Client from Environment Only

Environment:

```bash
export PROJECT_ID="your-project-id"
export LOCATION="us-central1"
```

Code:

```python
from greycloud import GreyCloudClient
from google.genai import types

client = GreyCloudClient()  # GreyCloudConfig is created from env

contents = [
    types.Content(
        role="user",
        parts=[types.Part.from_text(text="Summarize the benefits of Vertex AI.")]
    )
]

response = client.generate_content(contents)
print(response.text)
```

### 5.2 Per-Request Overrides

```python
response = client.generate_content(
    contents,
    temperature=0.7,
    max_output_tokens=1024,
    system_instruction="You are a concise technical assistant.",
)
```

### 5.3 Streaming Generation

By default, streaming yields plain text strings representing the generated content chunks:

```python
for chunk in client.generate_content_stream(contents):
    print(chunk, end="", flush=True)
```

If you need access to candidate metadata, usage metrics, or safety ratings, you can pass `return_chunks=True` to yield the raw `GenerateContentResponse` chunk objects instead of strings:

```python
for chunk in client.generate_content_stream(contents, return_chunks=True):
    # chunk is a google.genai.types.GenerateContentResponse object
    print(chunk.text, end="", flush=True)
```

To stop early, close the stream: `stream.close()`, or `await stream.aclose()` on the async client. The connection to Google is closed before that call returns, and on the async client the rate limiter slot is free again. Leaving an `async for` loop with `break` does not close the stream by itself, so wrap it in `contextlib.aclosing`:

```python
from contextlib import aclosing
from greycloud import GreyCloudAsyncClient

async def first_chunk(contents):
    client = GreyCloudAsyncClient()
    async with aclosing(client.generate_content_stream(contents)) as stream:
        async for chunk in stream:
            return chunk
```

### 5.4 Automatic Retry & Auth Recovery

```python
from google.genai import types

contents = [
    types.Content(
        role="user",
        parts=[types.Part.from_text(text="Give me a short creative story about a robot therapist.")]
    )
]

response = client.generate_with_retry(
    contents,
    max_retries=5,
    streaming=False,
)

print(response.text)
```

For streaming with retry:

```python
for chunk in client.generate_with_retry(
    contents,
    max_retries=5,
    streaming=True,
):
    print(chunk, end="", flush=True)
```

To stream raw response chunk objects with retry logic, pass `return_chunks=True`:

```python
for chunk in client.generate_with_retry(
    contents,
    max_retries=5,
    streaming=True,
    return_chunks=True,
):
    print(chunk.text, end="", flush=True)
```

### 5.5 Token Counting with Fallback

```python
from google.genai import types

contents = [
    types.Content(
        role="user",
        parts=[types.Part.from_text(text="Count the tokens in this example message.")]
    )
]

token_count = client.count_tokens(
    contents,
    system_instruction="You are a helpful assistant.",
)

print(f"Total tokens: {token_count}")
```

If the underlying API is unavailable, GreyCloud falls back to an approximate character-based count.

### 5.6 Context Caching for Cost Savings

Context caching allows you to cache large content (documents, code, media) and reuse it across multiple requests without re-sending tokens each time. This provides significant cost savings:

- **Cached token discount**: 75-90% off input token costs (depending on model)
- **Storage cost**: $1.00 per million tokens per hour (prorated by minute)

```python
from greycloud import GreyCloudConfig, GreyCloudCache

config = GreyCloudConfig(project_id="your-project-id")
cache_client = GreyCloudCache(config)

# Cache a large document (must meet minimum token threshold: 1,024-4,096 tokens)
large_document = "..." # Your large content here

cache = cache_client.create_cache_from_text(
    text=large_document,
    display_name="my-document-cache",
    system_instruction="You are a helpful document analyst.",
    ttl_seconds=3600,  # 1 hour
)

print(f"Cache created: {cache.name}")
print(f"Cached tokens: {cache.usage_metadata.total_token_count}")

# Query the cache multiple times (each query uses cached tokens at discounted rate)
questions = [
    "Summarize the main points",
    "What are the key findings?",
    "List any recommendations",
]

for question in questions:
    response = cache_client.generate_with_cache(
        cache_name=cache.name,
        prompt=question,
    )
    print(f"Q: {question}")
    print(f"A: {response.text}\n")

# IMPORTANT: Delete cache when done to stop storage charges
cache_client.delete_cache(cache.name)
```

You can also cache GCS files:

```python
cache = cache_client.create_cache_from_files(
    file_uris=[
        "gs://your-bucket/document1.pdf",
        "gs://your-bucket/document2.txt",
    ],
    display_name="multi-file-cache",
    ttl_seconds=7200,  # 2 hours
)
```

Cache management:

```python
# List all caches
for cached_content in cache_client.list_caches():
    info = cache_client.get_cache_info(cached_content)
    print(f"{info['name']}: {info.get('total_token_count', 'N/A')} tokens")

# Extend cache TTL before it expires
cache_client.update_cache_ttl(cache.name, ttl_seconds=7200)

# Delete all caches with a specific display name
cache_client.delete_all_caches(display_name_filter="my-document-cache")
```

**Note**: Context caching is a paid feature and not available in the free tier.

### 5.7 Using Cached Content with GreyCloudClient

You can also use cached content directly with `GreyCloudClient` by passing the `cached_content` parameter:

```python
from greycloud import GreyCloudConfig, GreyCloudClient, GreyCloudCache
from google.genai import types

config = GreyCloudConfig(project_id="your-project-id")

# Create cache
cache_client = GreyCloudCache(config)
cache = cache_client.create_cache_from_text(
    text=large_document,
    display_name="my-cache",
    ttl_seconds=3600,
)

# Use with GreyCloudClient
client = GreyCloudClient(config)

contents = [
    types.Content(
        role="user",
        parts=[types.Part.from_text(text="Summarize the document")]
    )
]

response = client.generate_content(
    contents,
    cached_content=cache.name,  # Use the cache
)

# Streaming also works with cached content
for chunk in client.generate_content_stream(
    contents,
    cached_content=cache.name,
):
    print(chunk, end="", flush=True)

# Clean up
cache_client.delete_cache(cache.name)
```

### 5.8 Vertex AI Search as a Tool

```python
from greycloud import GreyCloudConfig, GreyCloudClient
from google.genai import types

config = GreyCloudConfig(
    project_id="your-project-id",
    location="us-central1",
    use_vertex_ai_search=True,
    vertex_ai_search_datastore=(
        "projects/PROJECT_ID/locations/LOCATION/"
        "collections/default_collection/dataStores/DATASTORE_ID"
    ),
)

client = GreyCloudClient(config)

contents = [
    types.Content(
        role="user",
        parts=[types.Part.from_text(text="Using the knowledge base, explain the benefits of renewable energy.")]
    )
]

response = client.generate_content(contents)
print(response.text)
```

With `use_vertex_ai_search=True`, the default `grounding_mode="inject"` runs a GreyCloud-side Discovery Engine search and injects the top results as a `<grounding_sources>` block into the prompt (the legacy `tools.retrieval` tool is dropped). Set `grounding_mode="tool"` to keep the legacy `tools.retrieval` behavior instead. The active path is logged at INFO level per request — enable INFO logging to see whether `grounding_mode=inject` or `tool` is in use.

By default the search query is the verbatim text of the last user message. Pass `grounding_query` to search a distilled query instead — useful when the last turn is a workflow instruction ("Great, now let's do the summary.") rather than content — and `grounding=False` to skip grounding for a single call:

```python
# Ground a template/step turn with a distilled domain query:
response = client.generate_content(
    contents, grounding_query="distributed consensus raft election safety invariants"
)

# A conversational turn: no search at all.
response = client.generate_content(contents, grounding=False)
```

For automatic suppression of short conversational turns, set `min_grounding_query_chars` in `GreyCloudConfig` (default `0`, off): when the effective query — `grounding_query` if given, else the last user message — is shorter than the threshold, the search is skipped and generation proceeds ungrounded.

**Changelog note (0.3.15):** 0.3.12 first requested paragraph-scale extractive answers unconditionally (the behavior persisted through 0.3.14; 0.3.13 was never published to PyPI), which broke search for any datastore built with *chunking config* (HTTP 400: `max_extractive_answer_count must be not specified when the datastore is using 'chunking config'`). From 0.3.15 the extractive spec is opt-in via `extractive_content_spec=True` and the snippets-only payload (the pre-0.3.12 wire behavior, accepted by every datastore type) is the default. Callers on chunked datastores need no action; callers wanting extractive answers set `extractive_content_spec=True` in `GreyCloudConfig`.

To see exactly which sources informed a response (e.g. to show the user the reference material behind a citation), pass `on_grounding`, a callback receiving the list of `GroundingSource` objects that are being injected — fired once per generate, after the search decision and before the model call. It fires with an empty list when the search ran but found nothing, and does not fire when grounding was skipped entirely (`grounding=False`, threshold skip, tools override, or inject mode disabled):

```python
def show_sources(sources):
    for s in sources:
        print(f"[{s.index}] {s.title} — {s.link}")

response = client.generate_content(contents, on_grounding=show_sources)
```

### 5.9 Batch Processing with GCS

Batch jobs use a GCS bucket for request input and result output. Set `batch_gcs_bucket` (and optionally `gcs_bucket` for general uploads). The batch API expects JSONL input following the Vertex AI REST `GenerateContentRequest` schema: one line per request, each line a JSON object with a `request` key containing `contents` (plus `model` when the request sets one) and optional `generationConfig`, `systemInstruction`, `safetySettings`, `tools`, `toolConfig` and `cachedContent` (all camelCase).

- **Serialization (0.6.0):** contents and `GenerateContentConfig` are serialized through the SDK's own JSON form, so every part type (text, `file_data`, `inline_data` bytes, function calls/responses) and config field (`response_schema`, `response_json_schema`, safety settings, tools, ...) reaches the job. Client-only SDK options (`http_options`, `automatic_function_calling`, `automatic_continuation`) are dropped. A dict `config` is still treated as a raw `generationConfig`.
- **Config defaults:** batch fills whatever a request leaves unset from the config — `max_output_tokens`, `thinking_level` and `include_thoughts` — with the same Gemini 4 defaults (`MEDIUM`, thoughts on) as online calls. Sampling parameters, system instruction and safety settings come from each request only.
- **Model:** the job runs on the job-level `model` (`create_batch_job(model=...)`, default `config.model`), and Gemini 4 sanitization follows that model.
- **Labels:** `InlinedRequest.metadata` and `config.labels` are **not** forwarded because Vertex rejects numeric string values in proto label fields — use prompt-embedded ID tags (e.g. `[SLICE_ID:...]`) for request matching.
- **Results:** request files and default results prefixes are unique per job (timestamp + random suffix), so jobs created in the same second never collide. Vertex writes `predictions.jsonl` under the job's destination directory; `download_batch_results` downloads it (the newest one if a destination was reused). `monitor_batch_job` tolerates transient poll failures and gives up only after 5 consecutive failed rounds, chaining the last error.
- **GCS credentials:** uploads and downloads use the same credentials as the genai client (including `sa_email` impersonation and the gcloud fallback).

```python
from greycloud import GreyCloudConfig, GreyCloudBatch
from google.genai import types
import json

config = GreyCloudConfig(
    project_id="your-project-id",
    batch_gcs_bucket="your-project-batch-jobs",  # Must exist; used for batch I/O
)

batch = GreyCloudBatch(config)

# Upload a couple of JSON docs (use same bucket via bucket_name)
files = [
    {"name": "data1.json", "content": json.dumps({"key": "value"})},
    {"name": "data2.json", "content": json.dumps({"key2": "value2"})},
]

file_uris = batch.upload_files_to_gcs(files, bucket_name=config.batch_gcs_bucket)

batch_requests = []
for filename, gcs_uri in file_uris.items():
    batch_requests.append(
        types.InlinedRequest(
            model=config.model,
            contents=[
                {
                    "role": "user",
                    "parts": [
                        {"text": f"Analyze {filename}: "},
                        {"file_data": {"file_uri": gcs_uri, "mime_type": "application/json"}},
                    ],
                }
            ],
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=65535,
            ),
        )
    )

batch_job = batch.create_batch_job(batch_requests)
batch_job = batch.monitor_batch_job(batch_job)

output_file = batch.download_batch_results(batch_job, "results.jsonl")
print(f"Batch results saved to: {output_file}")
```

### 5.10 Custom Auth (Advanced)

```python
from greycloud.auth import create_client

client = create_client(
    project_id="your-project-id",
    location="us-central1",
    sa_email="service-account@project.iam.gserviceaccount.com",  # Optional
    use_api_key=False,
)
```

Note: `create_client` never spawns an interactive `gcloud auth application-default login` unless you pass `auto_reauth=True` (or export `AUTO_REAUTH=1`) — see [§2](#2-why-use-greycloud-instead-of-google-genai-directly).

### 5.11 Supplying your own credentials

By default GreyCloud looks for credentials itself (Application Default
Credentials, then the gcloud CLI). To decide the identity yourself, pass a
callable:

```python
from google.oauth2 import service_account
from greycloud import GreyCloudClient, GreyCloudConfig

config = GreyCloudConfig(
    project_id="my-project",
    location="us",
    credentials_provider=lambda: (
        service_account.Credentials.from_service_account_file("/run/secrets/sa.json")
    ),
)
client = GreyCloudClient(config)
```

- It covers generation, token counting, grounding, batch, storage and cache
  clients. GreyCloud adds the `cloud-platform` scope if the credentials need one.
- It is the only identity used. If the callable fails or returns something
  else, `greycloud.errors.CredentialsProviderError` is raised; ADC,
  impersonation and gcloud are never tried. Combining it with `use_api_key` or
  `sa_email` is an error.
- It is called again when credentials stop working, so read the key *inside*
  the callable: a replaced key file then works without a restart. It may be
  called from worker threads.
- A token the server refuses with a 401 before it expires is replaced at once
  for generation, on the next search for grounding, and by google-auth for
  storage. Batch and cache clients have no retry loop and keep such a token
  until it expires (about an hour); create a new `GreyCloudBatch` or
  `GreyCloudCache` to replace it sooner.
- The callable's own error text is withheld from messages and logs because it
  can quote the key. Log inside the callable if you need the details.

See `examples/own_credentials.py` for a complete script.

### 5.12 Turning off Cache Writes per Request

`disable_cache_writes=True` works on `generate_content`,
`generate_content_stream` and `generate_with_retry` of both clients:

```python
client.generate_with_retry(contents, model="gemini-4-hydrogen", disable_cache_writes=True)
```

**It has no effect on Vertex AI yet.** google-genai (through 3.12.0) refuses
the field on Vertex clients and Google documents no Vertex request format, so
the request is sent without it, one warning per model is logged, and you pay
for any cache writes. GreyCloud checks the installed SDK rather than a version
number: once an SDK release sends the field on Vertex, the option takes effect
for Gemini 4 Hydrogen and later without a GreyCloud update.
`greycloud.cache_control.cache_write_opt_out_supported(model)` reports whether
it does, without a network call. If Google documents a request field first, send
it yourself with `http_options={"extra_body": {...}}`.

---

## Release Notes

### 0.7.0

**Requires `google-genai` 3.9+ (`>=3.9.0,<4.0.0`).** Stay on
`greycloud<0.7` for google-genai 2.x. No documented name, signature or
default was removed or changed.

- **HTTP client**: google-genai 3.x uses `httpx2` instead of `httpx` and no
  longer installs `httpx`. Code of yours that catches `httpx` exceptions from
  GreyCloud calls must catch the `httpx2` ones. GreyCloud now declares
  `httpx2` and `requests`, which it imports directly.
- **TLS certificates**: `httpx2` verifies against the operating system's
  certificate store instead of `certifi`, unless `SSL_CERT_FILE` or
  `SSL_CERT_DIR` is set. Slim containers need the `ca-certificates` package.
- New: `GreyCloudConfig.credentials_provider`, see
  [§5.11](#511-supplying-your-own-credentials) and `examples/own_credentials.py`.
- New: `disable_cache_writes=True` per request. Accepted now, effective once
  Vertex AI supports it; see
  [§5.12](#512-turning-off-cache-writes-per-request).
- New: `thinking_level="XHIGH"` for `gemini-4-hydrogen` and `gemini-4-neon`,
  the Gemini 4 models documented to accept it.
- Closing a stream early (`aclose()` / `close()`) now closes the SDK stream and
  its HTTP connection and frees the rate limiter slot before returning.
- One attempt is one request even with `aiohttp` installed: google-genai
  otherwise re-sends dropped async requests on its own, on top of `max_retries`.
  An explicit `http_options.retry_options` still wins.
- **HTTP 504 is no longer retried.** google-genai sends `request_timeout` to
  the server as its deadline, so a 504 is a timed-out generation, and retrying
  ran and could bill it again. Other 5xx, 408 and 429 are retried as before.
- A read timeout is no longer retried when the call was made inside an `except`
  block handling another error, such as falling back to a second model after a
  503. google-auth's `TimeoutError` counts as a timeout too.
- An auth rebuild no longer closes the connection of a sync request or stream
  still running on the old client.
- Batch storage uses the credentials its client was created with, without
  reading google-genai private attributes. Grounding no longer reuses cached
  credentials after `get_credentials` was replaced, and drops them on a 401.
- Falling back from Application Default Credentials to the gcloud CLI, or from
  a missing impersonated account to the source identity, now logs a warning.
  The fallbacks themselves are unchanged.
- `endpoint="https://aiplatform.googleapis.com/"` with a trailing slash follows
  `location` like the default does, instead of pinning the global endpoint.

### 0.6.0

Hardening release from a full code review. **Behavior changes** (review
before upgrading):

- **Default `location` is now `global`** (was `us-east4`, a leftover from one
  application). Set `LOCATION`/`GCP_LOCATION` or `location=` to pin a region.
- **Automatic continuation is off by default** (`automatic_continuation=False`):
  one GreyCloud call is one HTTP request. A response ending in
  `finish_reason=CONTINUATION` is returned as-is and logged; opt back in with
  `automatic_continuation=True`.
- **Retries are selective**: only HTTP 408/429/5xx and connection errors are
  retried. Other 4xx, request timeouts and deterministic Python errors raise
  on the first attempt (previously ~65 s and 6 requests later).
- **Auth errors are classified structurally** (401, google-auth
  `RefreshError`/`DefaultCredentialsError`, then narrow phrases). `403
  PERMISSION_DENIED`, `Deadline expired` and ids containing `403` no longer
  trigger client rebuilds or interactive logins.
- **Batch honors config-level** `max_output_tokens`, `thinking_level` and
  `include_thoughts` (with Gemini 4 defaults) for requests that don't set
  them, and sanitizes for the job-level model.

Fixes:

- The gcloud-token fallback (no ADC, logged-in `gcloud`) crashed every
  request with `AttributeError: _quota_project_id`; its credentials now
  initialize properly and refresh themselves via `gcloud` before expiry, so
  long-lived `.client` handles keep working.
- Batch JSONL no longer crashes on `file_data`, `response_schema` or safety
  settings, and no longer drops `inline_data`, function parts, `tools`,
  `tool_config` or `response_json_schema`; no more `"model": null` lines.
- Batch GCS access uses the resolved (impersonated) credentials instead of
  silently falling back to ADC.
- Batch jobs created in the same second no longer share request files or
  results prefixes; `monitor_batch_job` survives transient poll failures.
- The async client's `max_concurrency` now bounds streaming calls (the slot
  is held for the whole stream).
- The sync client picks up a successful interactive re-login instead of
  asking for another one on every retry.
- `count_tokens`' character fallback no longer crashes on `parts=None` or
  dict contents (sync) and counts dict text (async).
- Async inject-mode grounding resolves and refreshes credentials off the event
  loop and reuses them across searches instead of minting a token per search.

### 0.5.0

**Breaking:** Python 3.11+ is now required (previously 3.10), matching
`google-genai` 2.34+. Stay on `greycloud<0.5` if you need Python 3.10.

- **Gemini 4 support** (`gemini-4-argon`; the higher-tier `gemini-4-carbon`
  reached GA on 2026-11-10 with the same request contract): sampling
  parameters (`temperature`, `top_p`, `top_k`) and penalties are dropped,
  `thinking_level` (`LOW`/`MEDIUM`/`HIGH`, default `MEDIUM`) replaces
  `thinking_budget`, and explicit `cached_content` / `GreyCloudCache` usage is
  rejected with a clear error — Gemini 4 relies on automatic implicit caching.
  The same rules apply to batch JSONL generation, in both the dict- and
  object-config branches of `upload_batch_requests_to_gcs`; direct batch
  uploads fall back to `config.model` when no per-request or job-level model
  is given.
- **Streaming options**: `return_events` yields structured `{"text": ...}` /
  `{"thought": ...}` events; `on_thought` delivers thinking tokens as they
  arrive, accepts sync or async callbacks, and keeps firing when
  `return_chunks=True` (thought text is delivered before the raw chunk is
  yielded). `request_timeout` is honored per call, merges into an
  `http_options` object you pass yourself (a plain dict works too), and is
  validated on the call like the config — an int (never a bool) >= 1.
- **`include_thoughts` is tri-state** (`Optional[bool]`, default `None`):
  unset, no `includeThoughts` field is sent on non-Gemini-4 models — the
  0.4.x behavior. Gemini 4 resolves an unset value to `True`; an explicit
  `True`/`False` — in the config or per-call `thinking_config` — is honored
  everywhere.
- **Reasoning-token accounting**: the async rate limiter reconciles estimated
  prompt tokens against the response's `usage_metadata` (the sum includes
  tool-use prompt tokens) and measures the delta against the clamped TPM
  charge.
- **Auth**: `create_client` now sends `v1beta1` and the configured timeout in
  `HttpOptions`.
- **Retry correctness**: a retried stream no longer replays text or thoughts
  already delivered (including when a thought callback fails), a raising
  callback cannot suppress a retry, and invalid generation config fails on
  the call itself — before the first request, any retry backoff, or a billed
  grounding search — for every entry point, streaming and not, sync and
  async. Passing both `thinking_config` and `thinkingConfig` raises a clear
  "not both" error instead of a generic validation failure.

---

## Documentation

All usage and configuration details are documented in this `README.md`. For additional examples, see:

- `examples/simple.py` – minimal content-generation script.
- `examples/caching.py` – context caching for cost-efficient repeated queries.
- `examples/grounding.py` – Vertex AI Search grounding, in inject and tool mode.
- `examples/own_credentials.py` – service account key file through
  `credentials_provider`, `disable_cache_writes`, and stopping a stream early.

## Requirements

- Python 3.11+
- Google Cloud Project with Vertex AI enabled
- `google-genai` 3.9 or later, below 4 (installed with `greycloud`)
- `google-auth` package (installed with `greycloud`, for OAuth)
- `httpx2` and `requests` packages (installed with `greycloud`)
- `google-cloud-storage` package (installed with `greycloud`; only needed if you use batch/GCS helpers)

---

## Testing

Run the test suite:

```bash
pytest
```

Run with coverage:

```bash
pytest --cov=greycloud --cov-report=html
```

## License

MIT License (see `LICENSE` file).

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
