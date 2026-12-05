"""Germany: the Federal Employment Agency's job search (https://github.com/bundesAPI/jobsuche-api).

Free, but unofficial: it is the API behind arbeitsagentur.de and could change without notice.
The search returns no description, so the top results' details are fetched one by one (fast, in parallel).
"""

import asyncio
import base64
import logging

from . import http, job

logger = logging.getLogger(__name__)

NAME = "bundesagentur"
BASE = "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service"
HEADERS = {"X-API-Key": "jobboerse-jobsuche"}  # the public key the website itself uses
LIMIT = 25
DETAIL_CONCURRENCY = 8


def supports(country):
    return country["code"].lower() == "de"


async def _details(session, semaphore, refnr):
    encoded = base64.b64encode(refnr.encode()).decode()
    async with semaphore:
        try:
            return await http.get_json(session, f"{BASE}/pc/v4/jobdetails/{encoded}", headers=HEADERS)
        except http.SourceError as e:
            logger.info("Bundesagentur details failed: %s", e)
            return {}


def _normalise(listing, details):
    refnr = listing.get("referenznummer", "")
    places = listing.get("stellenlokationen") or [{}]
    external = details.get("externeURL")
    return job(
        NAME,
        listing.get("stellenangebotsTitel"),
        listing.get("firma"),
        (places[0].get("adresse") or {}).get("ort"),
        details.get("stellenangebotsBeschreibung"),
        (listing.get("veroeffentlichungszeitraum") or {}).get("von") or listing.get("aenderungsdatum"),
        [
            {"publisher": details.get("allianzpartnerName"), "apply_link": external},
            {
                "publisher": "Bundesagentur für Arbeit",
                "apply_link": f"https://www.arbeitsagentur.de/jobsuche/jobdetail/{refnr}" if refnr else None,
            },
        ],
    )


async def search(session, term, country, region):
    params = {"was": term, "size": LIMIT, "page": 1, "angebotsart": 1, "veroeffentlichtseit": 30}
    if region:
        params.update(wo=region, umkreis=50)
    data = await http.get_json(session, f"{BASE}/pc/v6/jobs", params=params, headers=HEADERS)
    listings = data.get("ergebnisliste") or data.get("stellenangebote") or []
    semaphore = asyncio.Semaphore(DETAIL_CONCURRENCY)
    details = await asyncio.gather(*(_details(session, semaphore, x.get("referenznummer", "")) for x in listings))
    return [_normalise(listing, detail) for listing, detail in zip(listings, details, strict=True)]
