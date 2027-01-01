"""Measure the job sources' coverage and quality with real searches.

    uv run python scripts/probe_sources.py            # full matrix, free sources
    uv run python scripts/probe_sources.py --paid     # also SerpApi (needs SERP_API_KEY; ~3 paid calls per query)
                                                      # and The Jobs API (needs THEJOBSAPI_KEY,
                                                      # up to 50 jobs per query)
    uv run python scripts/probe_sources.py --quick    # one search per free source; exits 1 if any is broken

For each source: jobs found, jobs no other source had (after merging duplicates), and the share with a real
description (400+ characters), a date, an apply link and a title that matches the search.
"""

import argparse
import asyncio
import os
import statistics
import sys
import time
from datetime import UTC, datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REDIS_HOST", "")  # never touch a shared cache from here

import aiohttp  # noqa: E402

from config import Config  # noqa: E402
from src.dates import parse_date  # noqa: E402
from src.fetchers import aggregate, http, serpapi, title_matches  # noqa: E402
from src.jobs import process_jobs  # noqa: E402

# (search term, country name, country code, region). Mix of countries each source covers, English and local terms.
MATRIX = [
    ("data analyst", "Sweden", "se", "Stockholm"),
    ("sjuksköterska", "Sweden", "se", ""),
    ("software engineer", "Sweden", "se", ""),
    ("Data Analyst", "Germany", "de", "Berlin"),
    ("Pflegefachkraft", "Germany", "de", "München"),
    ("software engineer", "Germany", "de", ""),
    ("data analyst", "Switzerland", "ch", "Zurich"),
    ("software engineer", "Canada", "ca", ""),
    ("marketing manager", "Australia", "au", "Sydney"),
    ("accountant", "Poland", "pl", "Warsaw"),
]
PAID = {"serpapi", "thejobsapi"}  # only with --paid: every call, or every job returned, costs
# One cheap search per free source: the weekly health check
QUICK = {
    "jobtech": MATRIX[0],
    "bundesagentur": MATRIX[3],
    "jobicy": ("manager", "United States", "us", ""),  # a common search: rarer ones can be empty in a quiet week
    "adzuna": MATRIX[8],  # only runs where ADZUNA_APP_ID/KEY are set
}


def age_days(iso_date, now):
    date = parse_date(iso_date)
    return None if date is None else (now - date).days


async def probe_query(sources, term, country, region):
    """Per source: (jobs or None on error, error text, seconds)."""
    results = {}
    timeout = aiohttp.ClientTimeout(total=Config.HTTP_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for source in sources:
            if not source.supports(country):
                continue
            start = time.monotonic()
            try:
                jobs = await asyncio.wait_for(
                    source.search(session, term, country, region), Config.SOURCE_TIMEOUT_SECONDS
                )
                results[source.NAME] = (jobs, "", time.monotonic() - start)
            except Exception as e:  # report, don't stop
                results[source.NAME] = (None, repr(e)[:120], time.monotonic() - start)
    return results


async def serpapi_country_drift():
    """Countries added to or removed from Google Jobs (per SerpApi's public list) since SUPPORTED_COUNTRIES was set."""
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as session:
        listed = {c["country_code"] for c in await http.get_json(session, serpapi.COUNTRIES_URL)}
    return sorted(listed - serpapi.SUPPORTED_COUNTRIES), sorted(serpapi.SUPPORTED_COUNTRIES - listed)


def pct(part, whole):
    return f"{100 * part / whole:.0f}%" if whole else "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paid", action="store_true", help="include SerpApi and The Jobs API (cost paid usage)")
    parser.add_argument("--quick", action="store_true", help="one search per free source; exit 1 if any fails")
    args = parser.parse_args()

    names = [n for n in Config.SOURCES if args.paid or n not in PAID]
    sources = aggregate.load_sources(names)
    now = datetime.now(UTC)
    if args.quick:
        plan = [(QUICK[s.NAME], [s]) for s in sources if s.NAME in QUICK]
        skipped = [
            s.NAME
            for s in sources
            if s.NAME in QUICK and not s.supports({"name": QUICK[s.NAME][1], "code": QUICK[s.NAME][2]})
        ]
        if skipped:
            print(f"Skipped (not configured here): {', '.join(skipped)}\n")
    else:
        plan = [(query, sources) for query in MATRIX]

    totals, broken = {}, []
    print(
        "| search | country | source | jobs | only here | described | dated | linked | title match | median age | s |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for (term, country_name, code, region), query_sources in plan:
        country = {"name": country_name, "code": code}
        results = asyncio.run(probe_query(query_sources, term, country, region))
        found = [j for jobs, _, _ in results.values() if jobs for j in jobs]
        merged = process_jobs(found)
        where = f"{country_name}{', ' + region if region else ''}"
        for name, (jobs, error, seconds) in results.items():
            if jobs is None or not jobs:
                broken.append(f"{name}: {error or 'no jobs'} ({term}, {where})")
                print(f"| {term} | {where} | {name} | {'ERROR ' + error if error else 0} | | | | | | | {seconds:.1f} |")
                continue
            n = len(jobs)
            only = sum(job["sources"] == [name] for job in merged)
            described = sum(len(j["description"]) >= 400 for j in jobs)
            dated = sum(age_days(j["date_posted"], now) is not None for j in jobs)
            linked = sum(bool(j["apply_options"]) for j in jobs)
            matching = sum(title_matches(j["title"], term) for j in jobs)
            ages = [a for a in (age_days(j["date_posted"], now) for j in jobs) if a is not None]
            median_age = f"{statistics.median(ages):.0f} d" if ages else "-"
            print(
                f"| {term} | {where} | {name} | {n} | {only} | {pct(described, n)} | {pct(dated, n)} | "
                f"{pct(linked, n)} | {pct(matching, n)} | {median_age} | {seconds:.1f} |"
            )
            t = totals.setdefault(name, [0, 0, 0, 0])
            t[0] += n
            t[1] += only
            t[2] += described
            t[3] += matching

    print("\n| source | jobs | only here | described | title match |\n|---|---|---|---|---|")
    for name, (n, only, described, matching) in totals.items():
        print(f"| {name} | {n} | {only} | {pct(described, n)} | {pct(matching, n)} |")
    added, removed = asyncio.run(serpapi_country_drift())
    if added or removed:
        broken.append(f"SerpApi's Google Jobs countries changed: added {added}, removed {removed}; update serpapi.py")
    if broken:
        print("\nProblems:\n- " + "\n- ".join(broken))
    if args.quick and broken:
        sys.exit(1)


if __name__ == "__main__":
    main()
