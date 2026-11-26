"""
Async rate limiting for Vertex AI / GenAI API calls.

Enforces RPM (requests per minute), TPM (tokens per minute), and concurrency
limits to stay within Vertex AI quotas.
"""

import asyncio
import contextlib
import logging
from typing import AsyncIterator

from aiolimiter import AsyncLimiter

logger = logging.getLogger(__name__)


class VertexRateLimiter:
    """
    Rate limiter for Vertex AI API calls.

    Enforces three limits simultaneously:
    - RPM: requests per minute (token bucket)
    - TPM: tokens per minute (token bucket with weighted acquisition)
    - Concurrency: max active requests (semaphore)

    Default baselines are conservative Tier 1/2 quotas; size them to your
    project's actual Vertex AI quota.
    """

    def __init__(self, rpm: int = 60, tpm: int = 250_000, max_concurrency: int = 10):
        self.rpm = rpm
        self.tpm = tpm
        self.max_concurrency = max_concurrency
        self._rpm_limiter = AsyncLimiter(rpm, 60)
        self._tpm_limiter = AsyncLimiter(tpm, 60)
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def call_with_limits(self, prompt_tokens_est: int, api_call_coro):
        """
        Execute an API call while respecting rate limits.

        Args:
            prompt_tokens_est: Estimated token count for the request.
            api_call_coro: An awaitable API call (e.g. from client.aio.models).

        Returns:
            The API response.

        Raises:
            Whatever the underlying API call raises.
        """
        async with self.limits(prompt_tokens_est):
            return await api_call_coro

    @contextlib.asynccontextmanager
    async def limits(self, prompt_tokens_est: int) -> AsyncIterator[None]:
        """Acquire RPM, TPM and a concurrency slot for the ``async with`` body.

        The concurrency slot is held until the block exits, so wrap the
        *whole* lifetime of a streaming response (creation and iteration) in
        it — the SDK's streams are lazy and only send the request once
        iterated.
        """
        await self._rpm_limiter.acquire()
        # Clamp the TPM acquisition to the bucket capacity: a single request
        # cannot be split, so one whose estimate exceeds the per-minute budget
        # must still go through (it waits for a fresh window at worst) rather
        # than being categorically rejected. Without the clamp, any request
        # estimated above `tpm` — e.g. long-context prompts carrying a large
        # injected knowledge block — raises aiolimiter's
        # "Can't acquire more than the maximum capacity" ValueError on every
        # attempt and the client retries until the caller gives up. The
        # server's real TPM quota is enforced by Vertex itself.
        await self._tpm_limiter.acquire(min(prompt_tokens_est, self.tpm))
        async with self._semaphore:
            yield

    async def reconcile_usage(self, estimated_tokens: int, actual_tokens: int) -> None:
        """Reconcile actual token consumption (including thoughts) with TPM
        bucket.

        The delta is measured against what the bucket was actually charged —
        ``min(estimated_tokens, tpm)`` (see the clamp in
        :meth:`call_with_limits`) — so reconciliation only adds the
        newly-learned tokens, never re-paying tokens already accounted for.

        Best-effort: when the bucket is already depleted this never waits for
        the next refill window (up to 60s), and a failure is logged rather
        than raised — reconciliation runs after a successful response and
        inside the stream ``finally``, where raising would replace the real
        result/error.
        """
        # The bucket was charged min(estimate, tpm) at acquire time (see the
        # clamp in call_with_limits), so the new information for the bucket is
        # the difference from the clamped charge, not from the raw estimate.
        delta = actual_tokens - min(estimated_tokens, self.tpm)
        if delta <= 0:
            return
        amount = min(delta, self.tpm)
        try:
            if not self._tpm_limiter.has_capacity(amount):
                logger.warning(
                    "TPM bucket depleted; skipping reconciliation of %d tokens",
                    amount,
                )
                return
            await self._tpm_limiter.acquire(amount)
        except Exception as e:  # noqa: BLE001 - reconciliation must never break a call
            logger.warning("TPM reconciliation failed: %s", e)

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimate token count from text using len//4 heuristic."""
        return len(text) // 4
