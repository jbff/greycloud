"""
Per-request opt-out of cache writes (``disable_cache_writes=True``).

google-genai expresses the opt-out as ``cache_control`` with mode ``OFF``.
As of google-genai 3.12.0 that field raises ``ValueError`` on Vertex clients,
and Google documents no Vertex request format for it, so GreyCloud never
invents one: it asks the installed SDK. While the opt-out cannot be honored
the request is sent without it and a warning says so. It takes effect once an
installed SDK sends the field on Vertex, for the models Google says will
accept it (Gemini 4 Hydrogen and later, from January 12, 2027).
"""

import functools
import json
import logging
import re
import threading
from typing import Any, Dict, Optional, Set, Tuple

import httpx2
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# Google documents Vertex cache controls for "Gemini Hydrogen and later
# models". Argon and Carbon predate Hydrogen; Neon and Helium, and any later
# generation or codename, follow it. Capability-word names (``gemini-flash-
# latest``) and anything that is not a recognizable Gemini model id (tuned
# endpoints) are left out: sending an unsupported field would fail the call.
_CACHE_CONTROL_MODEL = re.compile(
    r"^gemini-(?:"
    r"4-(?!argon|carbon)[a-z]"
    r"|[5-9](?:$|[-.])"
    r"|[1-9]\d(?:$|[-.])"
    r"|(?!flash|pro|ultra|nano|omni|embedding|live|exp|robotics|computer)[a-z]"
    r")",
    re.IGNORECASE,
)

_warned: Set[Tuple[str, str]] = set()
_warned_lock = threading.Lock()


def _model_accepts_cache_control(model: str) -> bool:
    name = (model or "").strip().rstrip("/").rsplit("/", 1)[-1]
    return bool(_CACHE_CONTROL_MODEL.match(name))


def _probe_request_body(config: types.GenerateContentConfig) -> Any:
    """Return the JSON body the SDK would send to Vertex for ``config``.

    Uses only public SDK API and an in-memory transport: nothing leaves the
    process, and the API key and project are placeholders.
    """
    bodies = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json={"candidates": []})

    transport = httpx2.MockTransport(handler)
    with httpx2.Client(transport=transport) as http_client:
        client = genai.Client(
            vertexai=True,
            api_key="offline-probe",
            project="offline-probe",
            location="global",
            http_options=types.HttpOptions(
                base_url="https://offline-probe.invalid",
                httpx_client=http_client,
                httpx_async_client=httpx2.AsyncClient(transport=transport),
            ),
        )
        client.models.generate_content(
            model="gemini-4-hydrogen", contents="probe", config=config
        )
    return bodies[0]


@functools.lru_cache(maxsize=1)
def _sdk_sends_cache_control_on_vertex() -> bool:
    """True when the installed google-genai puts ``cache_control`` on the wire.

    Checked once per process by building one request offline with the field
    and one without, and comparing them.
    """
    base: Dict[str, Any] = {"automatic_continuation": False}
    try:
        without = _probe_request_body(types.GenerateContentConfig(**base))
        with_field = _probe_request_body(
            types.GenerateContentConfig(**base, cache_control=_cache_writes_off())
        )
    except Exception as e:  # noqa: BLE001 - a failed probe means "not supported"
        logger.debug("google-genai does not send cache_control on Vertex: %s", e)
        return False
    return with_field != without


def _cache_writes_off() -> types.RequestCacheControl:
    return types.RequestCacheControl(mode=types.RequestCacheControlMode.OFF)


def cache_write_opt_out_supported(model: str) -> bool:
    """Whether ``disable_cache_writes=True`` takes effect for ``model`` now.

    False means the option is accepted but the request is sent without it, so
    cache writes may be billed. Makes no network call.
    """
    return _model_accepts_cache_control(model) and _sdk_sends_cache_control_on_vertex()


def resolve_cache_write_opt_out(
    disable_cache_writes: Optional[bool], model: str
) -> Optional[types.RequestCacheControl]:
    """Return the ``cache_control`` value to send, or None to send nothing.

    Warns once per process and model when the opt-out was requested but
    cannot be honored.
    """
    if disable_cache_writes is None:  # an unset value a caller passed on
        return None
    if not isinstance(disable_cache_writes, bool):
        raise TypeError(
            f"disable_cache_writes must be a bool; got "
            f"{type(disable_cache_writes).__name__}"
        )
    if not disable_cache_writes:
        return None
    if not _model_accepts_cache_control(model):
        reason = (
            "Google does not document cache controls for this model on Vertex "
            "(they start with Gemini 4 Hydrogen)"
        )
    elif not _sdk_sends_cache_control_on_vertex():
        reason = f"google-genai {genai.__version__} cannot send cache_control on Vertex"
    else:
        return _cache_writes_off()

    key = (model, reason)
    with _warned_lock:
        first_time = key not in _warned
        _warned.add(key)
    if first_time:
        logger.warning(
            "disable_cache_writes=True has no effect for model %r: %s. Requests "
            "are sent without it, so cache writes may be billed. This warning "
            "is logged once per model.",
            model,
            reason,
        )
    return None
