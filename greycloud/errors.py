"""
Error classification shared by the sync and async retry loops.

Two questions are answered here, from structured data first and from the
error text only as a last resort:

* :func:`is_auth_error` — would rebuilding credentials (and, when opted in,
  an interactive re-login) plausibly fix this failure?
* :func:`is_retryable_error` — is this failure transient, so that the same
  request might succeed after a backoff?

Before 0.6.0 both clients retried *every* exception and matched auth errors
by raw substrings such as ``"403"`` or ``"expired"``. A 404 for an
unavailable model therefore took six requests and about 65 s to surface, a
``403 PERMISSION_DENIED`` (which no re-login can fix) triggered six client
rebuilds, and a ``504 Deadline expired`` was treated as an expired token.
"""

from typing import Iterator, Optional

# HTTP statuses worth retrying: request timeout, rate limit, and server-side
# failures (any 5xx).
_RETRYABLE_4XX = frozenset({408, 429})

# Exception types that signal a programming or request-shape error. Retrying
# the same call cannot change the outcome.
_DETERMINISTIC_TYPES = (
    ValueError,
    TypeError,
    AttributeError,
    KeyError,
    IndexError,
    NotImplementedError,
    AssertionError,
)

# Phrases that, in an error with no structured status, indicate a credential
# a re-login could repair. Deliberately narrow: bare "expired" matched
# "Deadline expired" and bare "403"/"credential" matched permission errors
# and project names.
AUTH_ERROR_PHRASES = (
    "unauthorized",
    "unauthenticated",
    "authentication failed",
    "authentication required",
    "authentication credentials",
    "token expired",
    "token has expired",
    "expired token",
    "token invalid",
    "invalid token",
    "credentials expired",
    "credentials have expired",
    "credentials has expired",
    "session expired",
    "reauth",
    "application-default login",
    "invalid_grant",
    "invalid_credentials",
    "failed to acquire oauth credentials",
    "could not automatically determine credentials",
)


def error_chain(error: BaseException) -> Iterator[BaseException]:
    """Yield ``error`` followed by its ``__cause__``/``__context__`` chain."""
    seen = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def status_code(error: BaseException) -> Optional[int]:
    """Return the HTTP status carried by ``error`` or its chain, if any.

    Understands google-genai ``APIError.code``, google-api-core
    ``GoogleAPICallError.code`` and httpx ``HTTPStatusError.response``.
    """
    for err in error_chain(error):
        for candidate in (
            getattr(err, "code", None),
            getattr(err, "status_code", None),
            getattr(getattr(err, "response", None), "status_code", None),
        ):
            if (
                isinstance(candidate, int)
                and not isinstance(candidate, bool)
                and 100 <= candidate <= 599
            ):
                return candidate
    return None


def _type_names(error: BaseException) -> Iterator[str]:
    for err in error_chain(error):
        yield type(err).__name__


def is_auth_error(error: BaseException) -> bool:
    """True when fresh credentials could plausibly fix ``error``.

    ``403 PERMISSION_DENIED`` is *not* an auth error: the caller is
    authenticated but not authorized, and no re-login changes that.
    """
    names = set(_type_names(error))
    if names & {"RefreshError", "DefaultCredentialsError", "Unauthenticated"}:
        return True

    code = status_code(error)
    if code is not None:
        return code == 401

    if names & {"PermissionDenied", "Forbidden"}:
        return False

    for err in error_chain(error):
        text = str(err).lower()
        if any(phrase in text for phrase in AUTH_ERROR_PHRASES):
            return True
    return False


def _is_timeout(error: BaseException) -> bool:
    """True for read/write/pool timeouts (not connect timeouts)."""
    for err in error_chain(error):
        name = type(err).__name__
        if name == "ConnectTimeout":
            return False
        if isinstance(err, TimeoutError) or name in (
            "ReadTimeout",
            "WriteTimeout",
            "PoolTimeout",
            "TimeoutException",
            "Timeout",
        ):
            return True
    return False


def is_retryable_error(error: BaseException) -> bool:
    """True when the same request may succeed after a backoff.

    Retried: HTTP 408/429/5xx, connection failures, and unknown non-HTTP
    errors. Not retried: any other HTTP status (400, 403, 404, ...), request
    timeouts (a timed-out generation would be re-run and re-billed for the
    full ``request_timeout`` each attempt), and deterministic Python errors
    (``ValueError``, ``TypeError``, ``AttributeError``, ...).
    """
    code = status_code(error)
    if code is not None:
        return code in _RETRYABLE_4XX or code >= 500
    if _is_timeout(error):
        return False
    if isinstance(error, _DETERMINISTIC_TYPES):
        return False
    return True
