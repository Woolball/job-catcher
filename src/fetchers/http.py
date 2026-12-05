"""Small HTTP helper shared by the sources (and replaced by recorded responses in tests)."""

import logging

import aiohttp

logger = logging.getLogger(__name__)

USER_AGENT = "JobCatcher/1.0 (+https://job-catcher.onrender.com)"


class SourceError(RuntimeError):
    """A source answered with an error or something unreadable."""


async def get_json(session, url, params=None, headers=None):
    """GET a JSON document; raises SourceError on HTTP errors or invalid JSON."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json", **(headers or {})}
    try:
        async with session.get(url, params=params, headers=headers) as response:
            if response.status != 200:
                body = await response.text()
                raise SourceError(f"HTTP {response.status} from {url}: {body[:200]}")
            return await response.json(content_type=None)
    except (aiohttp.ClientError, ValueError) as e:
        # Only the error type: aiohttp messages can contain the full URL, including API keys in the query
        raise SourceError(f"{url}: {type(e).__name__}") from e
