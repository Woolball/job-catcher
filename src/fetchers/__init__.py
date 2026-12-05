"""Job sources.

Each source module exposes:
    NAME: short identifier, used in config (SOURCES) and logs
    supports(country) -> bool: whether it has jobs for this country ({"name", "code"})
    async search(session, term, country, region) -> list[dict]: jobs posted in the last 30 days, as dicts with
        title, company, location, description (plain text), date_posted (ISO 8601, UTC),
        apply_options ([{"publisher", "apply_link"}]) and source (NAME)

`aggregate.fetch_jobs` runs every enabled source in parallel, caches results and merges them.
"""

import pandas as pd


class QuotaExceeded(RuntimeError):
    """The daily budget of paid API calls is used up."""


def iso_utc(value):
    """Any date/time a source gives (with or without time zone) as one ISO 8601 UTC format, or None."""
    date = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(date) else date.isoformat()


def job(source, title, company, location, description, date_posted, apply_options):
    """A job in the common shape every source returns."""
    return {
        "source": source,
        "title": (title or "").strip(),
        "company": (company or "").strip(),
        "location": (location or "").strip(),
        "description": description or "",
        "date_posted": iso_utc(date_posted),
        "apply_options": [o for o in apply_options if o.get("apply_link")],
    }


def title_matches(title, term):
    """True if the title contains at least half of the search term's meaningful words (e.g. 'Data Analyst')."""
    words = [w for w in term.lower().split() if len(w) > 2] or term.lower().split()
    title = (title or "").lower()
    return sum(w in title for w in words) * 2 >= len(words)
