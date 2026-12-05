"""Build the evaluation's job lists: for each persona, run its searches on free sources and save the jobs.

    python eval/collect.py            # writes eval/data/pools/<persona>.json (skips existing ones)
    python eval/collect.py --force    # rebuild all

Each pool is a frozen snapshot, so every ranking variant is scored on the same jobs and the same judgments.
A quarter of the jobs get a 500-character description for the ranker (what Adzuna provides), while the judge
always sees the full ad: this measures how well ranking copes with snippets.
"""

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REDIS_HOST", "")

import aiohttp  # noqa: E402

from config import Config  # noqa: E402
from eval.personas import PERSONAS  # noqa: E402
from src.fetchers import bundesagentur, http, iso_utc, jobicy, jobtech, title_matches  # noqa: E402
from src.fetchers import job as make_job  # noqa: E402
from src.utils import html_to_text  # noqa: E402

DATA = Path(__file__).parent / "data"
RESUMES_URL = "https://datasets-server.huggingface.co/rows?dataset=opensporks/resumes&config=default&split=train"
POOL_SIZE = 50
SNIPPET_SHARE, SNIPPET_CHARS = 0.25, 500
REGION_NAMES = {"München": ("münchen", "munich"), "Frankfurt am Main": ("frankfurt",)}


def load_resumes():
    """All CVs of the public collection, downloaded once."""
    path = DATA / "resumes.json"
    if not path.exists():
        rows = []
        for offset in range(0, 2484, 100):
            with urllib.request.urlopen(f"{RESUMES_URL}&offset={offset}&length=100", timeout=60) as response:
                page = json.load(response)
            rows += [
                {"id": r["row"]["ID"], "category": r["row"]["Category"], "text": r["row"]["Resume_str"]}
                for r in page["rows"]
            ]
        DATA.mkdir(exist_ok=True)
        path.write_text(json.dumps(rows))
    return {r["id"]: r for r in json.loads(path.read_text())}


def redact(text):
    """Collapse whitespace and remove licence numbers, e-mail addresses and phone numbers."""
    text = " ".join(text.split())
    text = re.sub(r"#\s*[A-Z]{0,4}\d{4,}", "#[redacted]", text)
    text = re.sub(r"\S+@\S+\.\w+", "[email]", text)
    return re.sub(r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}", "[phone]", text)


# --- Sources used only for evaluation (free, no key) -------------------------------------------------


async def himalayas(session, term):
    jobs = []
    for page in (1, 2):
        data = await http.get_json(session, "https://himalayas.app/jobs/api/search", params={"q": term, "page": page})
        for raw in data.get("jobs", []):
            places = raw.get("locationRestrictions") or []
            if places and "United States" not in places:
                continue
            jobs.append(
                make_job(
                    "himalayas",
                    raw.get("title"),
                    raw.get("companyName"),
                    "Remote (" + (", ".join(places) or "Anywhere") + ")",
                    html_to_text(raw.get("description")),
                    iso_utc(int(raw.get("pubDate") or 0) * 1_000_000_000 or None),
                    [{"publisher": "Himalayas", "apply_link": raw.get("applicationLink")}],
                )
            )
    return jobs


async def remotive(session, term):
    data = await http.get_json(session, "https://remotive.com/api/remote-jobs", params={"search": term, "limit": 40})
    return [
        make_job(
            "remotive",
            raw.get("title"),
            raw.get("company_name"),
            "Remote (" + (raw.get("candidate_required_location") or "") + ")",
            html_to_text(raw.get("description")),
            iso_utc(raw.get("publication_date")),
            [{"publisher": "Remotive", "apply_link": raw.get("url")}],
        )
        for raw in data.get("jobs", [])
        if any(
            w in (raw.get("candidate_required_location") or "Worldwide")
            for w in ("Worldwide", "USA", "United States", "Americas", "Anywhere")
        )
    ]


_arbeitnow_cache = []
_arbeitnow_lock = asyncio.Lock()


async def arbeitnow(session, term, region):
    async with _arbeitnow_lock:  # one download of the feed, page by page (it rate-limits bursts)
        if not _arbeitnow_cache:
            for page in range(1, 16):  # ~4,500 recent jobs
                data = await http.get_json(
                    session, "https://www.arbeitnow.com/api/job-board-api", params={"page": page}
                )
                _arbeitnow_cache.extend(data.get("data", []))
                await asyncio.sleep(1)
    names = REGION_NAMES.get(region, (region.lower(),)) if region else ()
    return [
        make_job("arbeitnow", raw.get("title"), raw.get("company_name"), raw.get("location"), html_to_text(raw.get("description")),
                 iso_utc(int(raw.get("created_at") or 0) * 1_000_000_000 or None), [{"publisher": "Arbeitnow", "apply_link": raw.get("url")}])
        for raw in _arbeitnow_cache
        if title_matches(raw.get("title") or "", term) and (not names or raw.get("remote") or any(n in (raw.get("location") or "").lower() for n in names))
    ]  # fmt: skip


async def search_persona(session, persona):
    name, code, region = persona["where"]
    country = {"name": name, "code": code}
    tasks = []
    for term in persona["terms"]:
        if code == "de":
            tasks += [bundesagentur.search(session, term, country, region), arbeitnow(session, term, region)]
        elif code == "se":
            tasks += [jobtech.search(session, term, country, region)]
        else:
            tasks += [jobicy.search(session, term, country, region), himalayas(session, term), remotive(session, term)]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for r in results:
        if isinstance(r, Exception):
            print(f"  {persona['key']}: a source failed: {r!r}")
    return [j for r in results if isinstance(r, list) for j in r]


def job_id(j):
    return hashlib.sha1(f"{j['source']}|{j['title']}|{j['company']}".encode()).hexdigest()[:10]


def build_pool(persona, jobs, seed):
    """Unique jobs with a description, at most POOL_SIZE (random sample), a quarter cut to snippets."""
    seen, unique = set(), []
    for j in jobs:
        key = (" ".join((j["title"] or "").lower().split()), (j["company"] or "").lower().strip())
        if key in seen or len(j["description"] or "") < 200:
            continue
        seen.add(key)
        unique.append(j)
    rng = random.Random(seed)
    pool = rng.sample(unique, POOL_SIZE) if len(unique) > POOL_SIZE else unique
    for j in pool:
        j["id"] = job_id(j)
        j["full_description"] = j["description"]
        j["snippet"] = rng.random() < SNIPPET_SHARE
        if j["snippet"]:
            j["description"] = j["description"][:SNIPPET_CHARS]
    return pool


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    resumes = load_resumes()
    (DATA / "pools").mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=Config.HTTP_TIMEOUT_SECONDS * 3)) as session:
        for index, persona in enumerate(PERSONAS):
            path = DATA / "pools" / f"{persona['key']}.json"
            if path.exists() and not args.force:
                continue
            jobs = await search_persona(session, persona)
            pool = build_pool(persona, jobs, seed=index)
            cv = redact(resumes[persona["cv_id"]]["text"])
            path.write_text(json.dumps({**persona, "cv_text": cv, "jobs": pool}, ensure_ascii=False, indent=1))
            sources = {}
            for j in pool:
                sources[j["source"]] = sources.get(j["source"], 0) + 1
            print(f"{persona['key']}: {len(jobs)} found, {len(pool)} kept {sources}")


if __name__ == "__main__":
    asyncio.run(main())
