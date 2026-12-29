"""
Caller-supplied Google credentials (``GreyCloudConfig.credentials_provider``).

The provider is a zero-argument callable returning google-auth credentials,
for example ones loaded from a service account key file. GreyCloud calls it
whenever it needs credentials afresh, so a replaced key is picked up without a
restart. Provided credentials are the only identity used: there is no fallback
to Application Default Credentials, impersonation or the gcloud CLI.
"""

import threading
from typing import Any, Callable, Optional

from google.auth import credentials as ga_credentials
from google.auth import exceptions as ga_exceptions

from .errors import CredentialsProviderError

CredentialsProvider = Callable[[], ga_credentials.Credentials]

_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)


def _load(provider: CredentialsProvider) -> ga_credentials.Credentials:
    """Call ``provider`` and validate the result.

    Errors name only the exception or result *type*, and the original
    exception is not chained: a key-parsing error can quote the key.
    """
    failure = None
    loaded: Any = None
    try:
        loaded = provider()
        if isinstance(loaded, ga_credentials.Credentials):
            # Service account credentials need a scope to mint a token.
            loaded = ga_credentials.with_scopes_if_required(loaded, _SCOPES)
    except Exception as e:  # noqa: BLE001 - re-raised below without its text
        failure = type(e).__name__
    if failure is not None:
        raise CredentialsProviderError(
            f"credentials_provider raised {failure} (details withheld because "
            "they may contain key material; no other credentials were tried)"
        )
    if not isinstance(loaded, ga_credentials.Credentials):
        raise CredentialsProviderError(
            "credentials_provider must return google.auth.credentials.Credentials; "
            f"got {type(loaded).__name__} (no other credentials were tried)"
        )
    return loaded


class ProvidedCredentials(ga_credentials.Credentials):
    """Credentials that go back to the provider when a refresh fails.

    Used by every client, so batch, storage and cache clients recover from a
    replaced key too, not only the clients with a retry loop.
    """

    def __init__(self, provider: CredentialsProvider):
        super().__init__()
        self._provider = provider
        self._refresh_lock = threading.Lock()
        self._reload_first = False
        self._rejected_token: Optional[str] = None
        self._adopt(_load(provider))

    def __repr__(self) -> str:
        return "<greycloud ProvidedCredentials>"

    __str__ = __repr__

    def _adopt(self, inner: ga_credentials.Credentials) -> None:
        self._inner = inner
        self._quota_project_id = getattr(inner, "quota_project_id", None)
        self._universe_domain = getattr(inner, "universe_domain", "googleapis.com")
        self.token = inner.token
        self.expiry = inner.expiry

    def reject_token(self) -> None:
        """The server refused the current token although it has not expired:
        go back to the provider before the next request."""
        with self._refresh_lock:
            self._rejected_token = self.token
            self.token = None
            self._reload_first = True

    def _reload(self, request: Any) -> None:
        inner = _load(self._provider)
        # A provider may hand out one shared object, still holding the token
        # that was refused.
        if not inner.valid or inner.token == self._rejected_token:
            inner.refresh(request)
        self._adopt(inner)

    def refresh(self, request: Any) -> None:
        stale_token = self.token
        with self._refresh_lock:
            if self.token != stale_token and self.valid:
                return  # another thread refreshed while this one waited
            reload_first, self._reload_first = self._reload_first, True
            if reload_first:
                self._reload(request)
            else:
                try:
                    self._inner.refresh(request)
                    self._adopt(self._inner)
                except ga_exceptions.TransportError:
                    # The network failed, not the key.
                    self._reload_first = False
                    raise
                except ga_exceptions.GoogleAuthError:
                    self._reload(request)
            self._reload_first = False
