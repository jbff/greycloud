"""
Prompt closing of google-genai response streams.

A google-genai stream is a chain of nested generators around one HTTP
response. Closing the outermost generator leaves the inner ones, and the HTTP
response, to garbage collection, which for async generators means "some later
event loop iteration". These helpers find the chain first, then close every
link and the response before returning. If a future SDK changes shape, the
outer stream is still closed and the rest falls back to garbage collection.
"""

import gc
import inspect
import logging
from typing import Any, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _is_sdk_generator(obj: Any) -> bool:
    if inspect.isasyncgen(obj):
        frame = obj.ag_frame
    elif inspect.isgenerator(obj):
        frame = obj.gi_frame
    else:
        return False
    if frame is None:
        return False
    return str(frame.f_globals.get("__name__", "")).startswith("google.genai")


def _is_sdk_response(obj: Any) -> bool:
    """google-genai's internal HttpResponse, recognized by its fields."""
    return (
        type(obj).__module__.startswith("google.genai")
        and "response_stream" in getattr(obj, "__dict__", {})
        and "byte_stream" in obj.__dict__
    )


def _traceback_locals(error: Optional[BaseException]) -> List[Any]:
    """Locals of the SDK frames ``error`` passed through."""
    found: List[Any] = []
    tb = error.__traceback__ if error is not None else None
    while tb is not None:
        frame, tb = tb.tb_frame, tb.tb_next
        if str(frame.f_globals.get("__name__", "")).startswith("google.genai"):
            found.extend(frame.f_locals.values())
    return found


def _chain(
    stream: Any, error: Optional[BaseException] = None
) -> Tuple[List[Any], List[Any]]:
    """Return (generators outermost first, HTTP responses) behind ``stream``.

    A generator that failed has dropped its frame, and with it the way to the
    links below; the traceback of ``error`` still leads there.
    """
    generators: List[Any] = [stream]
    responses: List[Any] = []
    seen = {id(stream)}
    queue = [stream]

    def follow(objects: List[Any]) -> None:
        for obj in objects:
            if id(obj) in seen:
                continue
            if _is_sdk_generator(obj):
                generators.append(obj)
            elif not _is_sdk_response(obj):
                continue
            seen.add(id(obj))
            queue.append(obj)

    follow(_traceback_locals(error))
    while queue:
        current = queue.pop(0)
        if _is_sdk_response(current):
            http_response = current.response_stream
            if (
                http_response is not None
                and not isinstance(http_response, list)
                and id(http_response) not in seen
            ):
                seen.add(id(http_response))
                responses.append(http_response)
            follow(list(current.__dict__.values()))
        elif _is_sdk_generator(current):
            # Locals (including closure variables) plus whatever a suspended
            # `for`/`async for` holds only on the frame's value stack.
            frame = getattr(current, "ag_frame", None) or getattr(
                current, "gi_frame", None
            )
            if frame is not None:
                follow(list(frame.f_locals.values()))
            follow(gc.get_referents(current))
    return generators, responses


def close_stream(stream: Any, error: Optional[BaseException] = None) -> None:
    """Close a sync stream and the HTTP response behind it. Never raises.

    ``error`` is the exception that ended the stream, if one did.
    """
    generators, responses = _chain(stream, error)
    for item in generators + responses:
        close = getattr(item, "close", None)
        if close is None:
            continue
        try:
            close()
        except Exception as e:  # noqa: BLE001 - must not mask the real result
            logger.debug("Closing a response stream failed: %s", type(e).__name__)


async def aclose_stream(stream: Any, error: Optional[BaseException] = None) -> None:
    """Close an async stream and the HTTP response behind it.

    Swallows ordinary errors; cancellation still propagates.
    """
    generators, responses = _chain(stream, error)
    for item in generators + responses:
        close = getattr(item, "aclose", None) or getattr(item, "close", None)
        if close is None:
            continue
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception as e:  # noqa: BLE001 - must not mask the real result
            logger.debug("Closing a response stream failed: %s", type(e).__name__)
