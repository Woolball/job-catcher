"""Sweden: Arbetsförmedlingen's JobTech JobSearch API (https://jobsearch.api.jobtechdev.se). Free, no key."""

from datetime import UTC, datetime, timedelta

from . import http, job

NAME = "jobtech"
URL = "https://jobsearch.api.jobtechdev.se/search"
LIMIT = 40


def supports(country):
    return country["code"].lower() == "se"


def _normalise(hit):
    employer = hit.get("employer") or {}
    address = hit.get("workplace_address") or {}
    apply_url = (hit.get("application_details") or {}).get("url")
    return job(
        NAME,
        hit.get("headline"),
        employer.get("name"),
        address.get("municipality") or address.get("region"),
        (hit.get("description") or {}).get("text"),
        hit.get("publication_date"),
        [
            {"publisher": None, "apply_link": apply_url},
            {"publisher": "Platsbanken", "apply_link": hit.get("webpage_url")},
        ],
    )


async def search(session, term, country, region):
    since = (datetime.now(UTC) - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%S")
    params = {"q": f"{term} {region}".strip(), "limit": LIMIT, "published-after": since}
    data = await http.get_json(session, URL, params=params)
    return [_normalise(hit) for hit in data.get("hits", [])]
