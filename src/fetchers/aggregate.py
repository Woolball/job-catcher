"""Run every enabled job source in parallel, with caching, timeouts and failure isolation."""

import asyncio
import hashlib
import importlib
import logging

import aiohttp
import pandas as pd

from config import Config

from .. import cache
from ..utils import filter_jobs_by_date
from . import QuotaExceeded

logger = logging.getLogger(__name__)


def load_sources(names):
    sources = []
    for name in names:
        try:
            sources.append(importlib.import_module(f"src.fetchers.{name}"))
        except ModuleNotFoundError:
            logger.error("Unknown job source '%s' in SOURCES; skipping it", name)
    return sources


SOURCES = load_sources(Config.SOURCES)


def _cache_key(source, term, country, region):
    identity = f"{source.NAME}|{term.lower()}|{country['code'].lower()}|{region.lower()}"
    return "jobs:v2:" + hashlib.sha256(identity.encode()).hexdigest()


async def _search_one(source, session, term, country, region):
    """Jobs from one source for one search term (cached). Never raises, except when the paid budget is used up."""
    key = _cache_key(source, term, country, region)
    cached = cache.get_json(key)
    if cached is not None:
        return cached
    try:
        jobs = await asyncio.wait_for(source.search(session, term, country, region), Config.SOURCE_TIMEOUT_SECONDS)
    except QuotaExceeded:
        raise
    except Exception as e:  # one broken source must never break the search
        logger.warning("Source %s failed: %r", source.NAME, e)
        return []
    if jobs:
        cache.set_json(key, jobs)
    return jobs


async def fetch_all(search_terms, country, region, sources=None):
    """Raw jobs (list of dicts) from every source that covers the country, for every search term."""
    sources = [s for s in (sources or SOURCES) if s.supports(country)]
    timeout = aiohttp.ClientTimeout(total=Config.HTTP_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [_search_one(s, session, term, country, region) for s in sources for term in search_terms]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    jobs = [j for r in results if isinstance(r, list) for j in r]
    quota_hit = any(isinstance(r, QuotaExceeded) for r in results)
    for r in results:
        if isinstance(r, Exception) and not isinstance(r, QuotaExceeded):
            logger.error("Search task failed: %r", r)
    if quota_hit:
        logger.error("Daily SerpApi budget reached; continuing with the free sources")
        if not jobs:
            raise QuotaExceeded("Daily SerpApi budget reached")
    return jobs


async def fetch_jobs(search_terms, country, region, interval):
    """All jobs posted within the interval, as one DataFrame (one row per ad, a `source` column per row)."""
    jobs = await fetch_all(search_terms, country, region)
    if not jobs:
        return pd.DataFrame()
    return filter_jobs_by_date(pd.DataFrame(jobs), Config.INTERVAL_MAPPING.get(interval, 30), "date_posted")


def coverage_summary(raw_df, merged_df):
    """One log-friendly line: per source, ads found, ads no other source had, and ads with a real description."""
    if raw_df.empty or "source" not in raw_df.columns:
        return f"{len(merged_df)} jobs"
    parts = []
    for name, group in raw_df.groupby("source"):
        only_here = int(merged_df["sources"].apply(lambda s, n=name: s == [n]).sum()) if not merged_df.empty else 0
        described = int((group["description"].fillna("").str.len() >= 400).sum())
        parts.append(f"{name}={len(group)} (unique {only_here}, described {described})")
    return f"{len(merged_df)} after merging; " + ", ".join(parts)


def attributions(sources, country):
    """Credits some sources require next to each of their ads (e.g. Adzuna's labelled link)."""
    by_name = {s.NAME: s for s in SOURCES}
    return [
        by_name[name].attribution(country)
        for name in sources or []
        if name in by_name and hasattr(by_name[name], "attribution")
    ]
