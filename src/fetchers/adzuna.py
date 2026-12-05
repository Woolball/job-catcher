"""Adzuna job search API (https://developer.adzuna.com). Free key; covers countries Google Jobs doesn't (AU, NZ, PL).

Terms: each displayed Adzuna ad must carry an "Adzuna" label (at least 116x23 px) linking to the local Adzuna
site; `attribution()` provides it. The job card shows it on the ad's "Adzuna" apply link (it goes to the local
Adzuna site), or as a separate label when there is no such link. Descriptions are snippets (~500 characters).
"""

from config import Config

from ..text import html_to_text
from . import http, job

NAME = "adzuna"
URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/1"
LIMIT = 50
# Country code -> local Adzuna site. These are all the countries the API serves.
SITES = {
    "at": "https://www.adzuna.at", "au": "https://www.adzuna.com.au", "be": "https://www.adzuna.be",
    "br": "https://www.adzuna.com.br", "ca": "https://www.adzuna.ca", "ch": "https://www.adzuna.ch",
    "de": "https://www.adzuna.de", "es": "https://www.adzuna.es", "fr": "https://www.adzuna.fr",
    "gb": "https://www.adzuna.co.uk", "in": "https://www.adzuna.in", "it": "https://www.adzuna.it",
    "mx": "https://www.adzuna.com.mx", "nl": "https://www.adzuna.nl", "nz": "https://www.adzuna.co.nz",
    "pl": "https://www.adzuna.pl", "sg": "https://www.adzuna.sg", "us": "https://www.adzuna.com",
    "za": "https://www.adzuna.co.za",
}  # fmt: skip


def supports(country):
    return bool(Config.ADZUNA_APP_ID and Config.ADZUNA_APP_KEY) and country["code"].lower() in SITES


def attribution(country):
    return {"label": "Adzuna", "url": SITES.get(country["code"].lower(), "https://www.adzuna.com")}


def _normalise(raw):
    return job(
        NAME,
        html_to_text(raw.get("title")),
        (raw.get("company") or {}).get("display_name"),
        (raw.get("location") or {}).get("display_name"),
        html_to_text(raw.get("description")),
        raw.get("created"),
        [{"publisher": "Adzuna", "apply_link": raw.get("redirect_url")}],
    )


async def search(session, term, country, region):
    params = {
        "app_id": Config.ADZUNA_APP_ID,
        "app_key": Config.ADZUNA_APP_KEY,
        "what": term,
        "results_per_page": LIMIT,
        "max_days_old": 30,
        "content-type": "application/json",
    }
    if region:
        params["where"] = region
    data = await http.get_json(session, URL.format(country=country["code"].lower()), params=params)
    return [_normalise(raw) for raw in data.get("results", [])]
