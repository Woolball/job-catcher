"""Job retrieval from Google Jobs via SerpApi (https://serpapi.com/google-jobs-api)."""

import asyncio
import hashlib
import logging
import random

import aiohttp
import pandas as pd

from config import Config

from .. import cache
from ..utils import devise_date_from_human_readable, filter_jobs_by_date, find_relative_date
from . import QuotaExceeded

logger = logging.getLogger(__name__)


def rename_serpapi_columns(jobs_df):
    jobs_df = jobs_df.rename(columns={"company_name": "company"})
    if "apply_options" in jobs_df.columns:
        jobs_df["apply_options"] = jobs_df["apply_options"].apply(
            lambda options: (
                [{"publisher": o.get("title"), "apply_link": o.get("link")} for o in options]
                if isinstance(options, list)
                else []
            )
        )
    return jobs_df


def _cache_key(params):
    identity = "|".join(f"{k}={params[k]}" for k in ("q", "location", "gl"))
    return "serpapi:" + hashlib.sha256(identity.encode()).hexdigest()


async def _get_page(session, params, retries=3, backoff_factor=0.5):
    """One SerpApi page with retries. Counts against the daily budget."""
    for attempt in range(retries):
        if cache.increment_daily("serpapi_calls") > Config.SERPAPI_DAILY_CALL_LIMIT:
            raise QuotaExceeded("Daily SerpApi budget reached")
        try:
            async with session.get(Config.SERP_API_URL, params=params) as response:
                if response.status == 200:
                    return await response.json()
                body = await response.text()
                logger.warning(
                    "SerpApi returned HTTP %s (attempt %s/%s): %s", response.status, attempt + 1, retries, body[:200]
                )
                if response.status in (400, 401, 403):
                    return None  # not worth retrying
        except (TimeoutError, aiohttp.ClientError) as e:
            logger.warning("SerpApi request failed: %r (attempt %s/%s)", e, attempt + 1, retries)
        await asyncio.sleep(backoff_factor * (2**attempt) + random.uniform(0, 0.1))
    return None


async def fetch_jobs_for_search_term(session, search_term, country, location):
    """Fetch up to NUM_SEARCH_PAGES pages for one search term, using the cache when possible."""
    params = {
        "engine": "google_jobs",
        "q": search_term,
        "location": location or country["name"],
        "gl": country["code"],
    }
    key = _cache_key(params)
    cached = cache.get_json(key)
    if cached is not None:
        logger.info("Cache hit: %s jobs", len(cached))
        return cached

    all_jobs = []
    page_params = {**params, "api_key": Config.SERP_API_KEY}
    for _ in range(Config.NUM_SEARCH_PAGES):
        data = await _get_page(session, page_params)
        if not data:
            break
        if data.get("error"):  # e.g. no results for this query, or an account problem
            logger.warning("SerpApi: %s", data["error"])
            break
        all_jobs.extend(data.get("jobs_results", []))
        next_page_token = data.get("serpapi_pagination", {}).get("next_page_token")
        if not next_page_token:
            break
        page_params["next_page_token"] = next_page_token

    logger.info("Fetched %s jobs for one search term", len(all_jobs))
    if all_jobs:
        cache.set_json(key, all_jobs)
    return all_jobs


async def fetch_jobs(search_terms, country, location, interval):
    """Fetch jobs concurrently for all search terms and return them as one DataFrame."""
    timeout = aiohttp.ClientTimeout(total=Config.HTTP_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [fetch_jobs_for_search_term(session, term, country, location) for term in search_terms]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    for result in results:
        if isinstance(result, QuotaExceeded):
            raise result
    all_jobs = [job for result in results if isinstance(result, list) for job in result]
    for result in results:
        if isinstance(result, Exception):
            logger.error("Search task failed: %r", result)
    if not all_jobs:
        return pd.DataFrame()

    all_jobs_df = pd.DataFrame(all_jobs)
    # SerpApi fills detected_extensions only for English results; otherwise the posted date
    # ("vor 3 Tagen", "il y a 2 jours") is one of the plain `extensions` labels.
    detected = all_jobs_df.get("detected_extensions", pd.Series(None, index=all_jobs_df.index, dtype=object))
    labels = all_jobs_df.get("extensions", pd.Series(None, index=all_jobs_df.index, dtype=object))
    all_jobs_df["posted_at"] = [
        (d.get("posted_at") if isinstance(d, dict) else None) or find_relative_date(e)
        for d, e in zip(detected, labels, strict=True)
    ]
    all_jobs_df = devise_date_from_human_readable(all_jobs_df, "posted_at", "date_posted")
    all_jobs_df = filter_jobs_by_date(all_jobs_df, Config.INTERVAL_MAPPING.get(interval, 30), "date_posted")
    if all_jobs_df.empty:
        return all_jobs_df
    return rename_serpapi_columns(all_jobs_df)
