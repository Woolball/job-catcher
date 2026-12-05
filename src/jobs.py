"""Cleaning the fetched job ads: normalised text, merged duplicates, tidy links, no low-quality job boards."""

import csv
import os
from datetime import UTC, datetime
from urllib.parse import urlparse

from rapidfuzz import process as rf_process
from rapidfuzz.fuzz import ratio

from config import Config

from .dates import parse_date
from .text import preprocess_text, tidy_description

_SECOND_LEVEL = {"co", "com", "ac", "gov", "org", "net", "edu"}
# Query parameters that only track clicks; everything else (often the job ID) is kept
_TRACKING_PARAMS = {"trk", "trackingid", "refid", "from", "src", "source", "ref", "gclid", "fbclid", "ved", "vjs", "tk"}
_BLOCKED = [name.lower() for name in Config.EXCLUDED_JOB_PUBLISHERS]


def extract_domain(url: str) -> str:
    """Readable site name from a URL, e.g. https://www.jobs.co.uk/x -> 'Jobs'."""
    parts = urlparse(url).hostname.split(".") if urlparse(url).hostname else [""]
    if len(parts) >= 3 and parts[-2] in _SECOND_LEVEL and len(parts[-1]) == 2:
        return parts[-3].capitalize()
    return (parts[-2] if len(parts) > 1 else parts[0]).capitalize()


def clean_url(url: str) -> str:
    """Normalise a job link for de-duplication: drop tracking parameters, fragments and LinkedIn country subdomains."""
    parsed = urlparse(url)
    host = parsed.netloc
    if "linkedin." in host and host.count(".") > 1:
        host = ".".join(host.split(".")[-2:])
    query = "&".join(
        param
        for param in parsed.query.split("&")
        if param and not (param.split("=")[0].lower() in _TRACKING_PARAMS or param.lower().startswith("utm_"))
    )
    return parsed._replace(netloc=host, query=query, fragment="").geturl()


def is_blocked_publisher(url: str) -> bool:
    """True for links to low-quality job boards. Matches whole domain labels, so 'otta' doesn't block 'lottery'."""
    host = (urlparse(url).hostname or "").lower()
    labels = set(host.split("."))
    return any(name in labels or ("." in name and name in host) for name in _BLOCKED)


def _is_safe_link(link):
    return isinstance(link, str) and link.lower().startswith(("https://", "http://"))


def _merge_groups(titles, companies, threshold=85):
    """Group ads that are the same job: same company key and near-identical titles (fuzzy ratio >= threshold).

    Returns lists of row positions, in first-seen order.
    """
    similarity = rf_process.cdist(titles, titles, scorer=ratio, score_cutoff=threshold)
    groups, assigned = [], set()
    for i in range(len(titles)):
        if i in assigned:
            continue
        members = [j for j in similarity[i].nonzero()[0] if j not in assigned and companies[j] == companies[i]]
        members = members or [i]
        assigned.update(members)
        groups.append(members)
    return groups


def _display_name(value):
    """A title or company name as shown on the page: trimmed, 'Unknown' if missing."""
    return (value if isinstance(value, str) and value else "Unknown").strip()


def _display_location(location) -> str:
    """The first part of a place ("Zürich, ZH, Schweiz" -> "Zürich"), short enough for one line of a job card."""
    first = str(location or "").split(",")[0].strip()
    return first if len(first) <= 40 else first[:39].rstrip() + "…"


def process_jobs(jobs: list[dict]) -> list[dict]:
    """Normalise text, merge duplicate ads (keeping every apply link) and drop ads with no usable link.

    Returns new dicts; the fetched ones are left untouched (they may sit in the cache).
    Plain lists and dicts instead of a pandas DataFrame: pandas alone took ~40 MB of the server's memory.
    """
    if not jobs:
        return []
    now = datetime.now(UTC)
    cleaned = []
    for raw in jobs:
        job = dict(raw)
        posted = parse_date(raw.get("date_posted"))
        job["date_posted"] = (posted or now).strftime("%b %d")
        job["posted_at"] = posted.isoformat() if posted else None  # the page shows "3 days ago"; unknown: nothing
        job["display_location"] = _display_location(raw.get("location"))
        job["display_title"] = _display_name(raw.get("title"))
        job["display_company"] = _display_name(raw.get("company")).title()
        job["title"] = preprocess_text(job["display_title"])
        # The ad as the visitor reads it; `description` becomes lowercased text for matching
        description = raw.get("description")
        job["display_description"] = tidy_description(description)
        job["description"] = f"{job['title']} {preprocess_text(description)}".strip()
        job["company"] = preprocess_text(job["display_company"])
        cleaned.append(job)

    # The same job is often listed on several boards: merge ads with the same company (first word of its
    # name, so "Acme AG" = "Acme") and a near-identical title
    first_words = [preprocess_text(next(iter(job["display_company"].split()), "")) for job in cleaned]

    merged = []
    for members in _merge_groups([job["title"] for job in cleaned], first_words):
        options = {}  # cleaned link -> publisher name; one link per publisher, first one wins
        for position in members:
            apply_options = cleaned[position].get("apply_options")
            for option in apply_options if isinstance(apply_options, list) else []:
                link = option.get("apply_link")
                if _is_safe_link(link) and not is_blocked_publisher(link):
                    publisher = option.get("publisher") or extract_domain(link)
                    if publisher not in options.values():
                        options.setdefault(clean_url(link), publisher)
        if options:
            # Keep the copy with the fullest description; remember every source that listed the job
            richest = max(members, key=lambda position: len(cleaned[position]["description"]))
            job = dict(cleaned[richest])
            job["apply_options"] = [{"publisher": publisher, "apply_link": link} for link, publisher in options.items()]
            job["sources"] = sorted({cleaned[p]["source"] for p in members if cleaned[p].get("source") is not None})
            merged.append(job)
    return merged


def dump_ranked_jobs(ranked_jobs: list[dict], file_path: str) -> None:
    """Write ranked results to a CSV file (local debugging, see the DUMP_RESULTS setting)."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    columns = list(dict.fromkeys(key for job in ranked_jobs for key in job))
    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns, quoting=csv.QUOTE_NONNUMERIC, escapechar="\\")
        writer.writeheader()
        writer.writerows(ranked_jobs)
