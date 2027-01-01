"""The Jobs API (https://thejobsapi.com/docs/jobs): jobs from career sites and job boards in 59 country codes, subject to account access and the link to the original posting. Paid, with a 14-day free trial.

Every request and every job returned counts against the plan, so each job title costs at most MAX_REQUESTS
requests and LIMIT jobs, and two daily budgets cap the rest.

Terms (https://thejobsapi.com/terms): each job shown must keep the link to the original posting (the first apply
link). Caching and ranking are allowed; no credit label is required.
"""

import asyncio
import hashlib
import logging

import aiohttp

from config import Config

from .. import cache
from . import http, job

logger = logging.getLogger(__name__)

NAME = "thejobsapi"
URL = "https://api.thejobsapi.com/v1/jobs"
LIMIT = 50
MAX_REQUESTS = 3  # per job title, retries included
MAX_WAIT_SECONDS = 5  # a longer "Retry-After" is not worth holding a search for
# Country code -> the API's code and its filter for a state or province given by name.
# Its UK regions are the four nations, not the counties the form lists, so there only towns are tried.
# The additional markets accept city names, without the subdivision filters above.
CITY_MARKETS = [
    "AE",
    "AR",
    "AT",
    "BE",
    "BG",
    "BR",
    "CH",
    "CL",
    "CN",
    "CO",
    "CR",
    "CZ",
    "DK",
    "EG",
    "ES",
    "FI",
    "FR",
    "GR",
    "GT",
    "HK",
    "HU",
    "ID",
    "IE",
    "IN",
    "IT",
    "JP",
    "KR",
    "LT",
    "LU",
    "MA",
    "MX",
    "MY",
    "NG",
    "NL",
    "NO",
    "NZ",
    "PE",
    "PH",
    "PK",
    "PL",
    "PT",
    "QA",
    "RO",
    "RS",
    "SA",
    "SE",
    "SG",
    "SK",
    "TH",
    "TR",
    "TW",
    "UA",
    "VN",
    "ZA",
]
COUNTRIES = {
    **{code.lower(): (code, None) for code in CITY_MARKETS},
    "us": ("US", "state"),
    "ca": ("CA", "province"),
    "gb": ("GB", None),
    "uk": ("GB", None),
    "au": ("AU", "region"),
    "de": ("DE", "region"),
}
ERRORS = {
    400: "a search parameter was refused",
    401: "the key was not accepted (check THEJOBSAPI_KEY; keys: https://thejobsapi.com/dashboard/keys)",
    402: "the free trial has ended and no plan is active (plans: https://thejobsapi.com/pricing)",
    403: "this country is not in the plan, or access is suspended (plans: https://thejobsapi.com/pricing)",
    429: "too many requests",
}


def supports(country):
    return bool(Config.THEJOBSAPI_KEY) and country["code"].lower() in COUNTRIES


def _reserve(counter, amount, limit):
    """Take up to `amount` from a daily budget; returns what was granted (0 when it is used up)."""
    over = cache.increment_daily(counter, amount) - limit
    granted = amount - min(max(over, 0), amount)
    if granted < amount:
        cache.increment_daily(counter, granted - amount)
    return granted


def _error(status, data):
    # Our own wording: the API's message can quote the search, which stays out of the logs
    reason = ERRORS.get(status, "the service is unavailable" if status >= 500 else "unexpected answer")
    if status == 429 and data.get("quota_exceeded"):
        kind = data["quota_exceeded"] if data["quota_exceeded"] in ("job", "request") else "usage"
        reason = f"the plan's {kind} allowance is used up (plans: https://thejobsapi.com/pricing)"
    return http.SourceError(f"HTTP {status} from The Jobs API: {reason}")


def _retry_delay(status, data, retry_after):
    """Seconds to wait before asking again, or None. A used-up allowance is also a 429, and never worth a retry."""
    if status not in (429, 502, 503) or data.get("quota_exceeded"):
        return None
    try:
        seconds = float(retry_after) if retry_after is not None else 1.0
    except ValueError:
        seconds = 1.0
    return seconds if 0 <= seconds <= MAX_WAIT_SECONDS else None


async def _get(session, params):
    headers = {
        "User-Agent": http.USER_AGENT,
        "Accept": "application/json",
        "Authorization": f"Bearer {Config.THEJOBSAPI_KEY}",
    }
    try:
        async with session.get(URL, params=params, headers=headers) as response:
            try:
                data = await response.json(content_type=None)
            except ValueError:
                data = None
            return response.status, data if isinstance(data, dict) else {}, response.headers.get("Retry-After")
    except (TimeoutError, aiohttp.ClientError, ValueError) as e:
        # Only the error type: the message can contain the URL with the search, or a key refused as a header
        raise http.SourceError(f"{URL}: {type(e).__name__}") from e


def _text(value):
    return value if isinstance(value, str) else ""


def _location(raw):
    places = raw.get("locations") if isinstance(raw.get("locations"), list) else []
    labels = [_text(place.get("label")) for place in places if isinstance(place, dict)]
    return next(filter(None, labels), "Remote" if raw.get("remote") or raw.get("work_arrangement") == "remote" else "")


def _normalise(raw):
    # Fields go through _text: one job with an odd value must not lose the whole page
    links = dict.fromkeys(_text(raw.get(key)) for key in ("url", "apply_url"))
    return job(
        NAME,
        _text(raw.get("title")),
        _text(raw.get("organization")),
        _location(raw),
        _text(raw.get("description_text")),
        _text(raw.get("posted_at")) or _text(raw.get("first_seen_at")),
        [{"publisher": None, "apply_link": link} for link in links if link],
    )


def _place_key(code, region):
    return "thejobsapi:place:" + hashlib.sha256(f"{code}|{region.lower()}".encode()).hexdigest()


def _places(code, region):
    """The filters to try for a region, in order. The form lists states and provinces, but a town may be typed.

    Only remember a working filter. A bad title can also cause a 400.
    """
    if not region:
        return [{}]
    subdivision = COUNTRIES[code][1]
    places = [{subdivision: region}, {"city": region}] if subdivision else [{"city": region}]
    known = cache.get_json(_place_key(code, region))
    return [place for place in places if known in place] or places


async def search(session, term, country, region):
    code = country["code"].lower()
    phrase = term.replace('"', " ").strip()
    places = _places(code, region)
    if not phrase:
        return []
    params = {"country": COUNTRIES[code][0], "title": f'"{phrase}"', "window": "30d", "description": "text"}
    raw_jobs, seen, received, cursor, retried = [], set(), 0, None, False
    for attempt in range(MAX_REQUESTS):
        wanted = _reserve("thejobsapi_jobs", LIMIT - received, Config.THEJOBSAPI_DAILY_JOB_LIMIT)
        if not wanted or not _reserve("thejobsapi_calls", 1, Config.THEJOBSAPI_DAILY_CALL_LIMIT):
            cache.increment_daily("thejobsapi_jobs", -wanted)
            logger.warning("The Jobs API: today's budget is used up; skipped until tomorrow (UTC)")
            break
        query = {**params, **places[0], "limit": wanted}
        if cursor:
            query["cursor"] = cursor
        page = []
        try:
            status, data, retry_after = await _get(session, query)
            if status == 200:
                if not isinstance(data.get("jobs"), list):
                    raise http.SourceError("The Jobs API: unreadable answer")
                page = data["jobs"]
        finally:
            cache.increment_daily("thejobsapi_jobs", len(page) - wanted)  # only the jobs that came back count

        delay = _retry_delay(status, data, retry_after)
        if status == 200:
            if region and not cursor:
                cache.set_json(_place_key(code, region), next(iter(places[0])))
            received += len(page)
            for raw in page:
                job_id = raw.get("id") if isinstance(raw, dict) else None
                if isinstance(raw, dict) and not (isinstance(job_id, int | str) and job_id in seen):
                    raw_jobs.append(raw)
                    seen.add(job_id if isinstance(job_id, int | str) else None)
            # A page can be short, or empty, while more jobs follow: only a missing cursor ends the search
            cursor = data.get("next_cursor")
            if not cursor or received >= LIMIT:
                break
        elif status == 400 and len(places) > 1 and not cursor:
            places.pop(0)  # not read as a state or province: ask for it as a town
        elif delay is not None and not retried and attempt + 1 < MAX_REQUESTS:
            retried = True
            await asyncio.sleep(delay)
        elif raw_jobs:
            logger.warning("%s; keeping the jobs already received", _error(status, data))
            break
        else:
            raise _error(status, data)
    return [_normalise(raw) for raw in raw_jobs[:LIMIT]]
