"""Cleaning the fetched job ads: normalised text, merged duplicates, tidy links, no low-quality job boards."""

import csv
import os
from urllib.parse import urlparse

import pandas as pd
from rapidfuzz import process as rf_process
from rapidfuzz.fuzz import ratio

from config import Config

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


def process_job_dataframe(jobs_df: pd.DataFrame) -> pd.DataFrame:
    """Normalise text, merge duplicate ads (keeping every apply link) and drop ads with no usable link."""
    if jobs_df.empty:
        return jobs_df

    dates = pd.to_datetime(jobs_df["date_posted"], errors="coerce", utc=True, format="ISO8601")
    jobs_df["date_posted"] = dates.fillna(pd.Timestamp.now(tz="UTC")).dt.strftime("%b %d")
    jobs_df["display_title"] = jobs_df["title"].fillna("").replace("", "Unknown").str.strip()
    jobs_df["display_company"] = jobs_df["company"].fillna("").replace("", "Unknown").str.strip().str.title()
    jobs_df["title"] = jobs_df["display_title"].apply(preprocess_text)
    # The ad as the visitor reads it; `description` below becomes lowercased text for matching
    jobs_df["display_description"] = jobs_df["description"].apply(tidy_description)
    jobs_df["description"] = (
        jobs_df["title"] + " " + jobs_df["description"].fillna("").apply(preprocess_text)
    ).str.strip()
    jobs_df["company"] = jobs_df["display_company"].apply(preprocess_text)
    jobs_df = jobs_df.reset_index(drop=True)
    has_source = "source" in jobs_df.columns

    # The same job is often listed on several boards: merge ads with the same company (first word of its
    # name, so "Acme AG" = "Acme") and a near-identical title
    first_word = jobs_df["display_company"].str.split().str[0].fillna("").apply(preprocess_text)

    rows = []
    for members in _merge_groups(jobs_df["title"].tolist(), first_word.tolist()):
        options = {}  # cleaned link -> publisher name; one link per publisher, first one wins
        for position in members:
            for option in (
                jobs_df.at[position, "apply_options"] if isinstance(jobs_df.at[position, "apply_options"], list) else []
            ):
                link = option.get("apply_link")
                if _is_safe_link(link) and not is_blocked_publisher(link):
                    publisher = option.get("publisher") or extract_domain(link)
                    if publisher not in options.values():
                        options.setdefault(clean_url(link), publisher)
        if options:
            # Keep the copy with the fullest description; remember every source that listed the job
            richest = max(members, key=lambda position: len(jobs_df.at[position, "description"]))
            row = jobs_df.loc[richest].copy()
            row["apply_options"] = [{"publisher": publisher, "apply_link": link} for link, publisher in options.items()]
            row["sources"] = sorted({jobs_df.at[position, "source"] for position in members}) if has_source else []
            rows.append(row)

    return pd.DataFrame(rows).reset_index(drop=True) if rows else jobs_df.iloc[0:0]


def dump_ranked_jobs(ranked_jobs_df: pd.DataFrame, file_path: str) -> None:
    """Write ranked results to a CSV file (local debugging, see the DUMP_RESULTS setting)."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    ranked_jobs_df.to_csv(file_path, quoting=csv.QUOTE_NONNUMERIC, escapechar="\\", index=False)
