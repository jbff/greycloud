#!/usr/bin/env python
"""Bring your own credentials, stream, and stop early.

Shows three options added in GreyCloud 0.7.0:

- ``credentials_provider``: GreyCloud uses only the identity you hand it, never
  Application Default Credentials or gcloud. The callable runs again when the
  credentials stop working, so a replaced key file needs no restart.
- ``disable_cache_writes``: asks for no cache writes on this request. Vertex AI
  does not support it yet; until it does, GreyCloud sends the request without
  it and logs one warning.
- Closing a stream early: the connection to Google is closed, and the rate
  limiter slot is free, by the time ``aclose()`` returns.

Requirements:
- PROJECT_ID: your Google Cloud project
- KEY_FILE: path to a service account key file with access to Vertex AI
- SA_EMAIL and USE_API_KEY must not be set; they select another identity

Usage:
    python examples/own_credentials.py
"""

import asyncio
import os
from contextlib import aclosing

from google.genai import types
from google.oauth2 import service_account

from greycloud import GreyCloudAsyncClient, GreyCloudConfig
from greycloud.cache_control import cache_write_opt_out_supported

MODEL = "gemini-4-hydrogen"


def load_credentials():
    # Read the file here, not once at startup, so a new key is picked up.
    return service_account.Credentials.from_service_account_file(os.environ["KEY_FILE"])


async def main():
    config = GreyCloudConfig(
        location="us",  # requests stay on the US multi-region endpoint
        model=MODEL,
        credentials_provider=load_credentials,
    )
    client = GreyCloudAsyncClient(config)
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text="Tell me a long story about a lighthouse.")],
        )
    ]

    print(f"Cache writes can be turned off: {cache_write_opt_out_supported(MODEL)}")

    stream = await client.generate_with_retry(
        contents, streaming=True, disable_cache_writes=True
    )
    received = 0
    # aclosing() calls stream.aclose() on the way out, also after an error.
    async with aclosing(stream):
        async for text in stream:
            print(text, end="", flush=True)
            received += len(text)
            if received > 500:
                print("\n[enough, stopping early]")
                break


if __name__ == "__main__":
    asyncio.run(main())
