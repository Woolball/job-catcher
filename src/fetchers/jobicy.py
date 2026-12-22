"""Remote jobs from Jobicy. Free, no key; listings must credit Jobicy and link to the Jobicy job page."""

from ..text import html_to_text
from . import http, job, title_matches
from .regions import place_includes_country

NAME = "jobicy"
URL = "https://jobicy.com/api/jobs"  # jobs from the last 7 days; docs: https://jobi.cy/apidocs
LIMIT = 15  # remote jobs complement local ones; don't let them crowd the list
REMOTE_ONLY = True  # finds remote jobs whatever the country: no local coverage


def supports(country):
    return True


def _normalise(raw):
    geo = raw.get("jobGeo") or "Anywhere"
    return job(
        NAME,
        raw.get("jobTitle"),
        raw.get("companyName"),
        f"Remote ({geo})",
        html_to_text(raw.get("jobDescription")),
        raw.get("pubDate"),
        [{"publisher": "Jobicy", "apply_link": raw.get("url")}],
    )


async def search(session, term, country, region):
    data = await http.get_json(session, URL, params={"count": 100, "tag": term})
    # Jobicy's tag search is loose: keep jobs open to the country whose title fits the search
    jobs = [
        raw
        for raw in data.get("jobs", [])
        if place_includes_country(raw.get("jobGeo"), country) and title_matches(raw.get("jobTitle"), term)
    ]
    return [_normalise(raw) for raw in jobs[:LIMIT]]
