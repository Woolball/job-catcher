"""Google Jobs via SerpApi (https://serpapi.com/google-jobs-api). Paid per call: every page counts."""

import asyncio
import logging
import random
from datetime import UTC, datetime

import aiohttp

from config import Config

from .. import cache
from ..dates import find_relative_date, parse_relative_date
from . import QuotaExceeded, job

logger = logging.getLogger(__name__)

NAME = "serpapi"
COUNTRIES_URL = "https://serpapi.com/google-jobs-countries.json"
# Countries Google Jobs serves, from COUNTRIES_URL (the weekly sources check warns when it changes).
# Others (e.g. Sweden, Poland, Australia, Ireland) are rejected with HTTP 400, so they are skipped.
SUPPORTED_COUNTRIES = {"ae", "ag", "ai", "ao", "ar", "as", "at", "be", "bf", "bh", "bi", "bj", "bo", "br", "bs",
    "bz", "ca", "cd", "cf", "cg", "ch", "ci", "cl", "cm", "co", "cr", "cu", "cv", "de", "dj", "dk", "dm", "do",
    "dz", "ec", "eg", "es", "fr", "ga", "gb", "gh", "gm", "gr", "gt", "gy", "hk", "hn", "ht", "id", "in", "iq",
    "it", "jm", "jo", "jp", "kw", "lk", "ly", "ma", "ml", "mu", "mx", "my", "mz", "na", "ng", "ni", "nl", "om",
    "pa", "pe", "ph", "pk", "pr", "ps", "pt", "py", "qa", "ru", "rw", "sa", "sg", "sl", "sn", "sr", "st", "sv",
    "td", "tg", "th", "tn", "tt", "tw", "ug", "uk", "us", "uy", "vc", "ve", "vi", "vn", "za", "zm", "zw"}  # fmt: skip

# Largest city of each served country: the last place to try when Google finds nothing for the country's name
# ("Switzerland" finds nothing, "Zurich" finds plenty). Google then still returns jobs around that city.
LARGEST_CITY = {
    "ae": "Dubai", "ag": "St. John's", "ai": "The Valley", "ao": "Luanda", "ar": "Buenos Aires", "as": "Pago Pago",
    "at": "Vienna", "be": "Brussels", "bf": "Ouagadougou", "bh": "Manama", "bi": "Bujumbura", "bj": "Cotonou",
    "bo": "Santa Cruz de la Sierra", "br": "Sao Paulo", "bs": "Nassau", "bz": "Belize City", "ca": "Toronto",
    "cd": "Kinshasa", "cf": "Bangui", "cg": "Brazzaville", "ch": "Zurich", "ci": "Abidjan", "cl": "Santiago",
    "cm": "Douala", "co": "Bogota", "cr": "San Jose", "cu": "Havana", "cv": "Praia", "de": "Berlin",
    "dj": "Djibouti", "dk": "Copenhagen", "dm": "Roseau", "do": "Santo Domingo", "dz": "Algiers", "ec": "Guayaquil",
    "eg": "Cairo", "es": "Madrid", "fr": "Paris", "ga": "Libreville", "gb": "London", "gh": "Accra", "gm": "Banjul",
    "gr": "Athens", "gt": "Guatemala City", "gy": "Georgetown", "hk": "Hong Kong", "hn": "Tegucigalpa",
    "ht": "Port-au-Prince", "id": "Jakarta", "in": "Mumbai", "iq": "Baghdad", "it": "Rome", "jm": "Kingston",
    "jo": "Amman", "jp": "Tokyo", "kw": "Kuwait City", "lk": "Colombo", "ly": "Tripoli", "ma": "Casablanca",
    "ml": "Bamako", "mu": "Port Louis", "mx": "Mexico City", "my": "Kuala Lumpur", "mz": "Maputo", "na": "Windhoek",
    "ng": "Lagos", "ni": "Managua", "nl": "Amsterdam", "om": "Muscat", "pa": "Panama City", "pe": "Lima",
    "ph": "Manila", "pk": "Karachi", "pr": "San Juan", "ps": "Ramallah", "pt": "Lisbon", "py": "Asuncion",
    "qa": "Doha", "ru": "Moscow", "rw": "Kigali", "sa": "Riyadh", "sg": "Singapore", "sl": "Freetown",
    "sn": "Dakar", "sr": "Paramaribo", "st": "Sao Tome", "sv": "San Salvador", "td": "N'Djamena", "tg": "Lome",
    "th": "Bangkok", "tn": "Tunis", "tt": "Port of Spain", "tw": "Taipei", "ug": "Kampala", "uk": "London",
    "us": "New York", "uy": "Montevideo", "vc": "Kingstown", "ve": "Caracas", "vi": "Charlotte Amalie",
    "vn": "Ho Chi Minh City", "za": "Johannesburg", "zm": "Lusaka", "zw": "Harare",
}  # fmt: skip

# Main language of served countries where it isn't English, for the last retry (`hl`, Google's interface language).
# Countries with several languages get the most spoken one.
LANGUAGE = {
    "ae": "ar", "ao": "pt", "ar": "es", "at": "de", "be": "fr", "bf": "fr", "bh": "ar", "bi": "fr", "bj": "fr",
    "bo": "es", "br": "pt", "cd": "fr", "cf": "fr", "cg": "fr", "ch": "de", "ci": "fr", "cl": "es", "cm": "fr",
    "co": "es", "cr": "es", "cu": "es", "cv": "pt", "de": "de", "dj": "fr", "dk": "da", "do": "es", "dz": "fr",
    "ec": "es", "eg": "ar", "es": "es", "fr": "fr", "ga": "fr", "gr": "el", "gt": "es", "hn": "es", "ht": "fr",
    "id": "id", "iq": "ar", "it": "it", "jo": "ar", "jp": "ja", "kw": "ar", "ly": "ar", "ma": "fr", "ml": "fr",
    "mx": "es", "mz": "pt", "ni": "es", "nl": "nl", "om": "ar", "pa": "es", "pe": "es", "pr": "es", "ps": "ar",
    "pt": "pt", "py": "es", "qa": "ar", "ru": "ru", "sa": "ar", "sn": "fr", "sr": "nl", "st": "pt", "sv": "es",
    "td": "fr", "tg": "fr", "th": "th", "tn": "fr", "tw": "zh-tw", "uy": "es", "ve": "es", "vn": "vi",
}  # fmt: skip


def supports(country):
    return bool(Config.SERP_API_KEY) and country["code"].lower() in SUPPORTED_COUNTRIES


async def _get_page(session, params, retries=3, backoff_factor=0.5):
    """One SerpApi page with retries. Counts against the daily budget."""
    for attempt in range(retries):
        if cache.increment_daily("serpapi_calls") > Config.SERPAPI_DAILY_CALL_LIMIT:
            raise QuotaExceeded("Daily SerpApi budget reached")
        try:
            async with session.get(Config.SERP_API_URL, params=params) as response:
                if response.status == 200:
                    return await response.json()
                body = " ".join((await response.text()).split())  # one line in the logs
                logger.warning(
                    "SerpApi returned HTTP %s (attempt %s/%s): %s", response.status, attempt + 1, retries, body[:200]
                )
                if response.status in (400, 401, 403):
                    return None  # not worth retrying
        except (TimeoutError, aiohttp.ClientError) as e:
            logger.warning("SerpApi request failed: %r (attempt %s/%s)", e, attempt + 1, retries)
        await asyncio.sleep(backoff_factor * (2**attempt) + random.uniform(0, 0.1))
    return None


def _posted_at(raw):
    # SerpApi fills detected_extensions only for English results; otherwise the posted date
    # ("vor 3 Tagen", "il y a 2 jours") is one of the plain `extensions` labels.
    detected = raw.get("detected_extensions")
    return (detected.get("posted_at") if isinstance(detected, dict) else None) or find_relative_date(
        raw.get("extensions")
    )


def _normalise(raw, now):
    return job(
        NAME,
        raw.get("title"),
        raw.get("company_name"),
        raw.get("location"),
        raw.get("description"),
        parse_relative_date(_posted_at(raw), now).isoformat(),
        [{"publisher": o.get("title"), "apply_link": o.get("link")} for o in raw.get("apply_options") or []],
    )


async def _pages(session, params):
    """Up to NUM_SEARCH_PAGES pages of results; stops early when Google has no more."""
    results = []
    params = {**params, "api_key": Config.SERP_API_KEY}
    for _ in range(Config.NUM_SEARCH_PAGES):
        data = await _get_page(session, params)
        if not data:
            break
        if data.get("error"):  # e.g. "Google hasn't returned any results for this query."
            logger.info("SerpApi: %s", data["error"])
            break
        page = data.get("jobs_results", [])
        results.extend(page)
        next_page_token = data.get("serpapi_pagination", {}).get("next_page_token")
        if not next_page_token or len(page) < 10:
            break
        params["next_page_token"] = next_page_token
    return results


def _tries(term, country, region):
    """The searches to try, in order, until one finds jobs. Each costs one call (more with extra pages).

    Google finds nothing for some searches that plainly have jobs, and which ones looks arbitrary: a place name
    ("Switzerland", while "Zurich" works), a common title ("product manager" in Switzerland, while "product manager
    jobs" works), or any title asked in English in a German-speaking country ("product owner" in Switzerland, Germany
    and Austria; fine in the UK). So an empty answer is retried a few ways, from the most to the least specific.
    """
    code = country["code"].lower()
    places = list(dict.fromkeys(p for p in (region, country["name"], LARGEST_CITY.get(code)) if p))
    tries = [("place" if i else "first", {"q": term, "location": place}) for i, place in enumerate(places)]
    tries.append(("with 'jobs'", {"q": f"{term} jobs", "location": places[0]}))
    if code in LANGUAGE:
        tries.append(("local language", {"q": term, "location": places[0], "hl": LANGUAGE[code]}))
    return tries


async def search(session, term, country, region):
    params = {"engine": "google_jobs", "gl": country["code"]}
    tries = _tries(term, country, region)
    raw_jobs = []
    for n, (label, extra) in enumerate(tries, start=1):
        raw_jobs = await _pages(session, {**params, **extra})
        if raw_jobs:
            if n > 1:  # how often the retries earn their calls; never the search text
                logger.info("SerpApi: found jobs on try %s of %s (%s)", n, len(tries), label)
            break
    else:
        logger.info("SerpApi: nothing after %s tries", len(tries))
    now = datetime.now(UTC)
    return [_normalise(raw, now) for raw in raw_jobs]
