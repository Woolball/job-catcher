"""Run every enabled job source in parallel, with caching, timeouts and failure isolation."""

import asyncio
import hashlib
import importlib
import logging
import time
from string import ascii_lowercase

import aiohttp

from config import Config

from .. import cache
from ..dates import filter_jobs_by_date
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


def local_countries(sources=None):
    """Codes of the countries at least one source covers with local jobs, not only remote ones (lowercase)."""
    local = [s for s in (sources or SOURCES) if not getattr(s, "REMOTE_ONLY", False)]
    codes = (a + b for a in ascii_lowercase for b in ascii_lowercase)
    return sorted(c for c in codes if any(s.supports({"code": c, "name": ""}) for s in local))


def _cache_key(source, term, country, region):
    identity = f"{source.NAME}|{term.lower()}|{country['code'].lower()}|{region.lower()}"
    scope = source.cache_scope() if hasattr(source, "cache_scope") else ""
    if scope:
        identity += f"|{scope}"
    return "jobs:v2:" + hashlib.sha256(identity.encode()).hexdigest()


async def _search_one(source, session, term, country, region, timings=None):
    """Jobs from one source for one search term (cached). Never raises, except when the paid budget is used up.

    `timings` (a dict), if given, records each source's slowest answer in seconds (cached answers aren't timed).
    """
    key = _cache_key(source, term, country, region)
    cached = cache.get_json(key)
    if cached is not None:
        return cached
    start = time.monotonic()
    try:
        jobs = await asyncio.wait_for(source.search(session, term, country, region), Config.SOURCE_TIMEOUT_SECONDS)
    except QuotaExceeded:
        raise
    except Exception as e:  # one broken source must never break the search
        logger.warning("Source %s failed: %r", source.NAME, e)
        return []
    finally:
        if timings is not None:
            timings[source.NAME] = max(timings.get(source.NAME, 0.0), time.monotonic() - start)
    if jobs:
        cache.set_json(key, jobs)
    return jobs


async def fetch_all(search_terms, country, region, sources=None):
    """Raw jobs (list of dicts) from every source that covers the country, for every search term."""
    sources = [s for s in (sources or SOURCES) if s.supports(country)]
    timeout = aiohttp.ClientTimeout(total=Config.HTTP_TIMEOUT_SECONDS)
    timings = {}
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [_search_one(s, session, term, country, region, timings) for s in sources for term in search_terms]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    if timings:  # where a search waits: the slowest source sets the pace
        logger.info("Source times: %s", ", ".join(f"{name} {seconds:.1f}s" for name, seconds in timings.items()))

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
    """All jobs posted within the interval: one dict per ad, each with its `source`."""
    jobs = await fetch_all(search_terms, country, region)
    return filter_jobs_by_date(jobs, Config.INTERVAL_MAPPING.get(interval, 30))


def coverage_summary(raw_jobs, merged_jobs):
    """One log-friendly line: per source, ads found, ads no other source had, and ads with a real description."""
    by_source = {}
    for job in raw_jobs:
        if job.get("source") is not None:
            by_source.setdefault(job["source"], []).append(job)
    if not by_source:
        return f"{len(merged_jobs)} jobs"
    parts = []
    for name, group in sorted(by_source.items()):
        only_here = sum(job.get("sources") == [name] for job in merged_jobs)
        described = sum(len(job.get("description") or "") >= 400 for job in group)
        parts.append(f"{name}={len(group)} (unique {only_here}, described {described})")
    return f"{len(merged_jobs)} after merging; " + ", ".join(parts)


def attributions(sources, country):
    """Credits some sources require next to each of their ads (e.g. Adzuna's labelled link)."""
    by_name = {s.NAME: s for s in SOURCES}
    return [
        by_name[name].attribution(country)
        for name in sources or []
        if name in by_name and hasattr(by_name[name], "attribution")
    ]
