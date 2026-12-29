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


class CredentialsProviderError(RuntimeError):
    """``GreyCloudConfig.credentials_provider`` failed or returned no usable
    credentials. No other credentials were tried. The message never includes
    the provider's own error text, which could quote key material."""


# HTTP statuses worth retrying: request timeout, rate limit, and server-side
# failures (any 5xx except 504).
_RETRYABLE_4XX = frozenset({408, 429})

# DEADLINE_EXCEEDED: the generation ran out of time on the server. The SDK
# sends ``request_timeout`` along as the server deadline, so this is the same
# event as a client-side read timeout.
_GATEWAY_TIMEOUT = 504

_AUTH_TYPE_NAMES = frozenset(
    {
        "RefreshError",
        "DefaultCredentialsError",
        "Unauthenticated",
        "CredentialsProviderError",
    }
)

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


def _own_status_code(err: BaseException) -> Optional[int]:
    """The HTTP status carried by ``err`` itself, ignoring its chain."""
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


def status_code(error: BaseException) -> Optional[int]:
    """Return the HTTP status carried by ``error`` or its chain, if any.

    Understands google-genai ``APIError.code``, google-api-core
    ``GoogleAPICallError.code`` and httpx/httpx2 ``HTTPStatusError.response``.
    """
    for err in error_chain(error):
        code = _own_status_code(err)
        if code is not None:
            return code
    return None


def _own_timeout(err: BaseException) -> Optional[bool]:
    """True for a read/write/pool timeout, False for a connect timeout, None
    for anything else. Ignores the chain.

    Matched by class name because the exception can come from httpx2, httpx,
    requests, aiohttp or google-auth depending on how the SDK is set up. A
    connect timeout happens before the request is sent, so nothing was billed.
    """
    name = type(err).__name__
    if name in ("ConnectTimeout", "ConnectionTimeoutError"):
        return False
    if isinstance(err, TimeoutError) or name in (
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "TimeoutException",
        # google.auth.exceptions.TimeoutError is not a builtin TimeoutError.
        "TimeoutError",
        "Timeout",
    ):
        return True
    return None


# Both classifiers walk the chain outermost first and let the first link that
# says anything decide. The chain can end in an unrelated exception: Python
# links whatever the caller was handling, so a fallback request made inside
# ``except`` for a 503 or an expired token carries that error too. It must not
# turn the fallback's own timeout into something retryable.


def is_auth_error(error: BaseException) -> bool:
    """True when fresh credentials could plausibly fix ``error``.

    ``403 PERMISSION_DENIED`` is *not* an auth error: the caller is
    authenticated but not authorized, and no re-login changes that.
    """
    for err in error_chain(error):
        name = type(err).__name__
        if name in _AUTH_TYPE_NAMES:
            return True
        if _own_timeout(err) is not None:
            return False
        code = _own_status_code(err)
        if code is not None:
            return code == 401
        if name in ("PermissionDenied", "Forbidden"):
            return False
        text = str(err).lower()
        if any(phrase in text for phrase in AUTH_ERROR_PHRASES):
            return True
    return False


def is_retryable_error(error: BaseException) -> bool:
    """True when the same request may succeed after a backoff.

    Retried: HTTP 408/429/5xx except 504, connection failures, and unknown
    non-HTTP errors. Not retried: any other HTTP status (400, 403, 404, ...),
    timeouts including HTTP 504 (a timed-out generation would be re-run and
    re-billed for the full ``request_timeout`` each attempt), and
    deterministic Python errors (``ValueError``, ``TypeError``,
    ``AttributeError``, ...).
    """
    if isinstance(error, _DETERMINISTIC_TYPES) and error.__cause__ is None:
        return False
    for err in error_chain(error):
        code = _own_status_code(err)
        if code is not None:
            return code in _RETRYABLE_4XX or (code >= 500 and code != _GATEWAY_TIMEOUT)
        timed_out = _own_timeout(err)
        if timed_out is not None:
            return not timed_out
        if type(err).__name__ in _AUTH_TYPE_NAMES:
            return True
    return not isinstance(error, _DETERMINISTIC_TYPES)
