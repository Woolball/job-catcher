"""Experimental job retrieval with the JobSpy scraper (pip install "job-catcher[scraper]").

Scraping job boards is fragile and may break when the boards change. Prefer the serpapi fetcher in production.
"""

import asyncio

import pandas as pd

from config import Config


def _scrape(search_term, country, location, interval):
    from jobspy import scrape_jobs  # optional dependency, imported only when this fetcher is used

    return scrape_jobs(
        site_name=["indeed", "linkedin", "glassdoor"],
        search_term=search_term,
        location=f"{location}, {country['name']}" if location else country["name"],
        results_wanted=Config.RESULTS_WANTED,
        hours_old=Config.INTERVAL_MAPPING.get(interval, 30) * 24,
        country_indeed=country["name"],
        linkedin_fetch_description=True,
    )


async def fetch_jobs(search_terms, country, location, interval):
    frames = await asyncio.gather(
        *(asyncio.to_thread(_scrape, term, country, location, interval) for term in search_terms)
    )
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    jobs_df = pd.concat(frames, ignore_index=True)
    jobs_df["apply_options"] = jobs_df.apply(
        lambda row: [{"publisher": row.get("site"), "apply_link": row["job_url"]}] if row.get("job_url") else [],
        axis=1,
    )
    return jobs_df
