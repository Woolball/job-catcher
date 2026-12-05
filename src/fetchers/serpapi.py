"""Google Jobs via SerpApi (https://serpapi.com/google-jobs-api). Paid per call: every page counts."""

import asyncio
import logging
import random
from datetime import UTC, datetime

import aiohttp

from config import Config

from .. import cache
from ..dates import find_relative_date, parse_relative_date
from . import QuotaExceeded, job

logger = logging.getLogger(__name__)

NAME = "serpapi"
COUNTRIES_URL = "https://serpapi.com/google-jobs-countries.json"
# Countries Google Jobs serves, from COUNTRIES_URL (the weekly sources check warns when it changes).
# Others (e.g. Sweden, Poland, Australia, Ireland) are rejected with HTTP 400, so they are skipped.
SUPPORTED_COUNTRIES = {"ae", "ag", "ai", "ao", "ar", "as", "at", "be", "bf", "bh", "bi", "bj", "bo", "br", "bs",
    "bz", "ca", "cd", "cf", "cg", "ch", "ci", "cl", "cm", "co", "cr", "cu", "cv", "de", "dj", "dk", "dm", "do",
    "dz", "ec", "eg", "es", "fr", "ga", "gb", "gh", "gm", "gr", "gt", "gy", "hk", "hn", "ht", "id", "in", "iq",
    "it", "jm", "jo", "jp", "kw", "lk", "ly", "ma", "ml", "mu", "mx", "my", "mz", "na", "ng", "ni", "nl", "om",
    "pa", "pe", "ph", "pk", "pr", "ps", "pt", "py", "qa", "ru", "rw", "sa", "sg", "sl", "sn", "sr", "st", "sv",
    "td", "tg", "th", "tn", "tt", "tw", "ug", "uk", "us", "uy", "vc", "ve", "vi", "vn", "za", "zm", "zw"}  # fmt: skip


def supports(country):
    return bool(Config.SERP_API_KEY) and country["code"].lower() in SUPPORTED_COUNTRIES


async def _get_page(session, params, retries=3, backoff_factor=0.5):
    """One SerpApi page with retries. Counts against the daily budget."""
    for attempt in range(retries):
        if cache.increment_daily("serpapi_calls") > Config.SERPAPI_DAILY_CALL_LIMIT:
            raise QuotaExceeded("Daily SerpApi budget reached")
        try:
            async with session.get(Config.SERP_API_URL, params=params) as response:
                if response.status == 200:
                    return await response.json()
                body = " ".join((await response.text()).split())  # one line in the logs
                logger.warning(
                    "SerpApi returned HTTP %s (attempt %s/%s): %s", response.status, attempt + 1, retries, body[:200]
                )
                if response.status in (400, 401, 403):
                    return None  # not worth retrying
        except (TimeoutError, aiohttp.ClientError) as e:
            logger.warning("SerpApi request failed: %r (attempt %s/%s)", e, attempt + 1, retries)
        await asyncio.sleep(backoff_factor * (2**attempt) + random.uniform(0, 0.1))
    return None


def _posted_at(raw):
    # SerpApi fills detected_extensions only for English results; otherwise the posted date
    # ("vor 3 Tagen", "il y a 2 jours") is one of the plain `extensions` labels.
    detected = raw.get("detected_extensions")
    return (detected.get("posted_at") if isinstance(detected, dict) else None) or find_relative_date(
        raw.get("extensions")
    )


def _normalise(raw, now):
    return job(
        NAME,
        raw.get("title"),
        raw.get("company_name"),
        raw.get("location"),
        raw.get("description"),
        parse_relative_date(_posted_at(raw), now).isoformat(),
        [{"publisher": o.get("title"), "apply_link": o.get("link")} for o in raw.get("apply_options") or []],
    )


async def _pages(session, params):
    """Up to NUM_SEARCH_PAGES pages of results; stops early when Google has no more."""
    results = []
    params = {**params, "api_key": Config.SERP_API_KEY}
    for _ in range(Config.NUM_SEARCH_PAGES):
        data = await _get_page(session, params)
        if not data:
            break
        if data.get("error"):  # e.g. "Google hasn't returned any results for this query."
            logger.info("SerpApi: %s", data["error"])
            break
        page = data.get("jobs_results", [])
        results.extend(page)
        next_page_token = data.get("serpapi_pagination", {}).get("next_page_token")
        if not next_page_token or len(page) < 10:
            break
        params["next_page_token"] = next_page_token
    return results


async def search(session, term, country, region):
    params = {"engine": "google_jobs", "q": term, "gl": country["code"]}
    # Google sometimes finds nothing for a place name: a town, or even a whole country (e.g. "Switzerland", while
    # "Zurich" works). Widen step by step: the town, the country, then no place at all, only the country code.
    places = [region, country["name"], None] if region else [country["name"], None]
    raw_jobs = []
    for place in places:
        raw_jobs = await _pages(session, {**params, "location": place} if place else params)
        if raw_jobs:
            break
    now = datetime.now(UTC)
    return [_normalise(raw, now) for raw in raw_jobs]
