"""
Authentication utilities for GreyCloud
"""

import logging
import os
import subprocess
import weakref
from typing import Any, Dict, Optional

try:
    import google.auth
    from google.auth import impersonated_credentials

    HAS_GOOGLE_AUTH = True
except ImportError:
    HAS_GOOGLE_AUTH = False
    google = None
    impersonated_credentials = None

from google import genai
from google.genai import types

from .credentials import CredentialsProvider, ProvidedCredentials

logger = logging.getLogger(__name__)

_GLOBAL_ENDPOINT = "https://aiplatform.googleapis.com"


def endpoint_for_location(location: Optional[str]) -> str:
    """Return the Vertex AI API base URL for ``location``.

    Multi-regions use the ``aiplatform.{loc}.rep`` hosts, every real region
    uses ``https://{region}-aiplatform.googleapis.com``, and ``global`` keeps
    the classic host. ``create_client`` derives the endpoint from the
    configured location so request traffic stays on the host the caller
    asked for instead of silently defaulting to the global endpoint (which
    is a data-residency violation for PHI deployments).
    """
    loc = (location or "global").strip().lower()
    if loc == "global":
        return _GLOBAL_ENDPOINT
    if loc in ("us", "eu"):
        return f"https://aiplatform.{loc}.rep.googleapis.com"
    return f"https://{loc}-aiplatform.googleapis.com"


def _auto_reauth_allowed(auto_reauth: bool) -> bool:
    """Whether spawning *interactive* browser re-auth is permitted.

    Interactive login (``gcloud auth application-default login``) is opt-in
    (``auto_reauth=True`` / ``AUTO_REAUTH=1``) and is never permitted while
    running under pytest, so tests can never trigger it. Non-interactive
    credential recovery (re-minting tokens, recreating clients) is not
    gated by this — see the clients' retry-time recovery paths.
    """
    if "PYTEST_CURRENT_TEST" in os.environ:
        return False
    return auto_reauth


# Substrings that identify a credential failure recoverable by (re-)login.
# Single source of truth for get_credentials' gcloud-fallback gate and the
# clients' auth-error detection, which were previously hand-maintained
# copies that had already drifted (e.g. "expired" missing from the sync
# client's list).
REAUTH_TRIGGER_MARKERS = (
    "application-default",
    "reauth",
    "login",
    "expired",
)


def is_reauth_trigger(error_str: str) -> bool:
    """True when a (lowercased) error string says a re-login would help."""
    return any(marker in error_str for marker in REAUTH_TRIGGER_MARKERS)


# Auth classification lives in greycloud.errors (structured status first,
# narrow phrases last). These names are kept for backward compatibility.
from .errors import AUTH_ERROR_PHRASES as AUTH_ERROR_MARKERS  # noqa: E402


def is_auth_error_message(combined_error: str) -> bool:
    """True when a (lowercased) error string looks authentication-related."""
    return any(marker in combined_error for marker in AUTH_ERROR_MARKERS)


# Lifetime GreyCloud assumes for a token minted by `gcloud auth
# print-access-token`. gcloud issues 1 h tokens; refreshing a little early
# keeps a long-lived client (e.g. polling ``client.interactions``) from ever
# sending an expired token.
_GCLOUD_TOKEN_LIFETIME_SECONDS = 50 * 60


def _gcloud_print_access_token(sa_email: Optional[str] = None) -> str:
    """Run ``gcloud auth print-access-token`` (optionally impersonating)."""
    cmd = ["gcloud", "auth", "print-access-token"]
    if sa_email:
        cmd += ["--impersonate-service-account", sa_email]
    return subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE).strip()


if HAS_GOOGLE_AUTH:
    from google.auth.credentials import Credentials as _BaseCredentials

    class GcloudTokenCredentials(_BaseCredentials):
        """google-auth Credentials backed by ``gcloud auth print-access-token``.

        Used when Application Default Credentials are unavailable but the
        gcloud CLI is logged in. Calls ``super().__init__()`` so every
        attribute google-auth and google-genai read (``quota_project_id``,
        ``expiry``, ...) exists, and carries a real expiry so the SDK
        re-mints the token through :meth:`refresh` before it lapses.
        """

        def __init__(
            self,
            access_token: str,
            sa_email: Optional[str] = None,
            lifetime_seconds: int = _GCLOUD_TOKEN_LIFETIME_SECONDS,
        ):
            super().__init__()
            self._sa_email = sa_email
            self._lifetime_seconds = lifetime_seconds
            self._set_token(access_token)

        def _set_token(self, access_token: str) -> None:
            import datetime

            self.token = access_token
            # google-auth compares expiry against a naive UTC "now".
            self.expiry = datetime.datetime.now(datetime.timezone.utc).replace(
                tzinfo=None
            ) + datetime.timedelta(seconds=self._lifetime_seconds)

        def refresh(self, request) -> None:  # noqa: ARG002 - google-auth API
            try:
                token = _gcloud_print_access_token(self._sa_email)
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                from google.auth.exceptions import RefreshError

                raise RefreshError(
                    "Failed to refresh the gcloud access token. Run "
                    "`gcloud auth login` (or `gcloud auth application-default "
                    "login`) and retry."
                ) from e
            self._set_token(token)

else:  # pragma: no cover - google-auth is a hard dependency of google-genai
    GcloudTokenCredentials = None  # type: ignore[assignment,misc]


def get_credentials(
    project_id: str,
    sa_email: Optional[str] = None,
    use_api_key: bool = False,
    api_key_file: str = "GOOGLE_CLOUD_API_KEY",
    auto_reauth: bool = False,
):
    """Resolve Google credentials using the existing chain:
    ADC -> SA impersonation -> gcloud token -> (opt-in) interactive login.
    Returns an API key string when use_api_key=True, else a google-auth
    Credentials object (same objects create_client uses today).

    The final interactive ``gcloud auth application-default login`` step
    runs only when ``auto_reauth=True`` and never under pytest; by default
    a failed gcloud fallback raises and the error message directs the
    caller to log in manually.
    """
    if use_api_key:
        try:
            with open(api_key_file, "r", encoding="utf-8") as f:
                api_key = f.read().strip()
        except FileNotFoundError:
            raise FileNotFoundError(
                f"API key file '{api_key_file}' not found. Either create it, or run without USE_API_KEY to use OAuth impersonation."
            )
        except Exception as e:
            raise Exception(f"Error reading API key file '{api_key_file}': {str(e)}")

        return api_key
    else:
        # Preferred path: use Google Auth + service account impersonation (if sa_email provided)
        # This requires your user to have roles/iam.serviceAccountTokenCreator on the service account.
        if not HAS_GOOGLE_AUTH:
            raise ImportError(
                "google-auth is required for OAuth. Install it in your venv (pip install google-auth)."
            )

        scopes = ["https://www.googleapis.com/auth/cloud-platform"]
        credentials = None

        # Try to get default credentials first
        try:
            source_creds, _ = google.auth.default(scopes=scopes)

            # If sa_email is provided, try impersonation
            if sa_email:
                try:
                    credentials = impersonated_credentials.Credentials(
                        source_credentials=source_creds,
                        target_principal=sa_email,
                        target_scopes=scopes,
                        lifetime=3600,
                    )
                except Exception as imp_error:
                    # If impersonation fails, fall back to regular credentials
                    error_str = str(imp_error).lower()
                    if "not found" in error_str or "gaia id not found" in error_str:
                        # Service account doesn't exist, use regular credentials
                        logger.warning(
                            "Service account impersonation failed (not found); "
                            "using the source identity instead. Set "
                            "credentials_provider to rule out fallbacks."
                        )
                        credentials = source_creds
                    else:
                        raise
            else:
                # No SA email provided, use regular credentials
                credentials = source_creds
        except Exception as adc_error:
            logger.warning(
                "Application Default Credentials failed (%s); falling back to "
                "whichever account the gcloud CLI is logged in to. Set "
                "credentials_provider to rule out fallbacks.",
                type(adc_error).__name__,
            )
            credentials = None

        # Fallback: ask gcloud to mint an access token
        if credentials is None:
            token_sa_email = sa_email
            try:
                if sa_email:
                    # Try impersonation via gcloud
                    token = subprocess.check_output(
                        [
                            "gcloud",
                            "auth",
                            "print-access-token",
                            "--impersonate-service-account",
                            sa_email,
                        ],
                        text=True,
                        stderr=subprocess.PIPE,
                    ).strip()
                else:
                    # Use regular gcloud token
                    token = subprocess.check_output(
                        [
                            "gcloud",
                            "auth",
                            "print-access-token",
                        ],
                        text=True,
                        stderr=subprocess.PIPE,
                    ).strip()
            except subprocess.CalledProcessError as e:
                # Check if this is an authentication error that requires re-login
                # text=True means gcloud's stderr is usually already a str;
                # tolerate bytes for robustness (hand-built exceptions).
                if e.stderr is None:
                    error_output = str(e)
                elif isinstance(e.stderr, bytes):
                    error_output = e.stderr.decode("utf-8", "replace")
                else:
                    error_output = e.stderr
                error_str = error_output.lower()

                if _auto_reauth_allowed(auto_reauth) and is_reauth_trigger(error_str):
                    # Try to automatically run gcloud auth application-default login
                    try:
                        # Note: This will require user interaction (browser) if not already authenticated
                        subprocess.run(
                            ["gcloud", "auth", "application-default", "login"],
                            check=True,
                            capture_output=False,  # Allow user interaction
                            text=True,
                        )
                        # Retry getting the token after re-authentication
                        if sa_email:
                            token = subprocess.check_output(
                                [
                                    "gcloud",
                                    "auth",
                                    "print-access-token",
                                    "--impersonate-service-account",
                                    sa_email,
                                ],
                                text=True,
                                stderr=subprocess.PIPE,
                            ).strip()
                        else:
                            token = subprocess.check_output(
                                [
                                    "gcloud",
                                    "auth",
                                    "print-access-token",
                                ],
                                text=True,
                                stderr=subprocess.PIPE,
                            ).strip()
                    except subprocess.CalledProcessError as login_error:
                        raise RuntimeError(
                            "Reauthentication is needed. Please run `gcloud auth application-default login` to reauthenticate."
                        ) from login_error
                    except Exception as login_error:
                        raise RuntimeError(
                            "Reauthentication is needed. Please run `gcloud auth application-default login` to reauthenticate."
                        ) from login_error
                elif sa_email and (
                    "not found" in error_str or "gaia id not found" in error_str
                ):
                    # Service account doesn't exist, try without impersonation
                    logger.warning(
                        "Service account impersonation via gcloud failed (not "
                        "found); using the gcloud account's own identity instead."
                    )
                    token_sa_email = None
                    try:
                        token = subprocess.check_output(
                            [
                                "gcloud",
                                "auth",
                                "print-access-token",
                            ],
                            text=True,
                            stderr=subprocess.PIPE,
                        ).strip()
                    except subprocess.CalledProcessError:
                        raise RuntimeError(
                            f"Service account '{sa_email}' not found. Either create it or set SA_EMAIL to an existing service account, "
                            "or unset SA_EMAIL to use your user credentials."
                        ) from e
                else:
                    raise RuntimeError(
                        "Failed to acquire OAuth credentials. Ensure you're logged into gcloud."
                    ) from e
            except Exception as e:
                raise RuntimeError(
                    "Failed to acquire OAuth credentials. Ensure you're logged into gcloud."
                ) from e

            # Wrap the raw token in Credentials that know how to re-mint it.
            # When the SA was not found and we fell back to the user's own
            # token, refresh must not impersonate either.
            credentials = GcloudTokenCredentials(token, sa_email=token_sa_email)

        return credentials


def create_client(
    project_id: str,
    location: str,
    sa_email: Optional[str] = None,
    use_api_key: bool = False,
    api_key_file: str = "GOOGLE_CLOUD_API_KEY",
    endpoint: str = "https://aiplatform.googleapis.com",
    api_version: str = "v1beta1",
    auto_reauth: bool = False,
    request_timeout: Optional[int] = 1200,
    *,
    credentials_provider: Optional[CredentialsProvider] = None,
) -> genai.Client:
    """
    Create and return a genai.Client with appropriate authentication

    Args:
        project_id: GCP project ID
        location: GCP location/region
        sa_email: Service account email for impersonation (optional)
        use_api_key: If True, use API key authentication instead of OAuth
        api_key_file: Path to API key file if using API key auth
        endpoint: API endpoint base URL
        api_version: API version (default: "v1beta1")
        auto_reauth: If True, automatically attempt re-authentication on failure
        request_timeout: Request timeout in seconds (default: 1200)
        credentials_provider: Zero-argument callable returning google-auth
            credentials. When given, they are the only identity used (see
            ``GreyCloudConfig.credentials_provider``)

    Returns:
        Authenticated genai.Client instance

    Raises:
        FileNotFoundError: If API key file not found when use_api_key=True
        ImportError: If google-auth not available and not using API key
        RuntimeError: If authentication fails (``CredentialsProviderError``
            when it was the credentials_provider)
    """
    # The endpoint follows the configured location by default. The
    # pre-0.4.3 behavior of always using the global host silently overrode
    # LOCATION on every model request, which is a data-residency violation
    # for regional/multi-regional locations. An explicit non-default
    # endpoint (GreyCloudConfig.endpoint) is still honored as-is.
    if (endpoint or "").rstrip("/") in ("", _GLOBAL_ENDPOINT):
        endpoint = endpoint_for_location(location)

    timeout_ms = (request_timeout * 1000) if request_timeout else None
    http_options = types.HttpOptions(
        base_url=endpoint,
        api_version=api_version,
        timeout=timeout_ms,
    )

    credentials: Any
    if credentials_provider is not None:
        if use_api_key or sa_email:
            raise ValueError(
                "credentials_provider cannot be combined with use_api_key or sa_email"
            )
        # The only identity: a failure raises instead of trying another one.
        credentials = ProvidedCredentials(credentials_provider)
    else:
        credentials = get_credentials(
            project_id=project_id,
            sa_email=sa_email,
            use_api_key=use_api_key,
            api_key_file=api_key_file,
            auto_reauth=auto_reauth,
        )

    if use_api_key:
        return genai.Client(
            vertexai=True,
            api_key=credentials,
            project=project_id,
            location=location,
            http_options=http_options,
        )

    client = genai.Client(
        vertexai=True,
        credentials=credentials,
        project=project_id,
        location=location,
        http_options=http_options,
    )
    _CLIENT_CREDENTIALS[client] = credentials
    return client


# Credentials each client was created with, so the storage client can use the
# same identity without reading the SDK's private attributes.
_CLIENT_CREDENTIALS: "weakref.WeakKeyDictionary[genai.Client, Any]" = (
    weakref.WeakKeyDictionary()
)


def credentials_for_client(client: Optional[genai.Client]) -> Any:
    """Credentials :func:`create_client` gave ``client``, or None if unknown."""
    return None if client is None else _CLIENT_CREDENTIALS.get(client)


def renew_if_same_token(client: genai.Client, refused: Any) -> None:
    """After a rebuild, do not resend the token the server just refused.

    A credentials provider may return one shared object that still holds it.
    """
    creds = credentials_for_client(client)
    if (
        isinstance(creds, ProvidedCredentials)
        and creds is not refused
        and creds.token is not None
        and creds.token == getattr(refused, "token", None)
    ):
        creds.reject_token()


def client_kwargs(config: Any, **overrides: Any) -> Dict[str, Any]:
    """:func:`create_client` arguments for a ``GreyCloudConfig``."""
    kwargs: Dict[str, Any] = {
        "project_id": config.project_id,
        "location": config.location,
        "sa_email": config.sa_email,
        "use_api_key": config.use_api_key,
        "api_key_file": config.api_key_file,
        "endpoint": config.endpoint,
        "api_version": config.api_version,
        "auto_reauth": config.auto_reauth,
        "request_timeout": config.request_timeout,
    }
    provider = getattr(config, "credentials_provider", None)
    if provider is not None:
        kwargs["credentials_provider"] = provider
    kwargs.update(overrides)
    return kwargs
