"""Anonymous notes: how the site is used, never by whom. They go to the server log and nowhere else.

"Visit:" lines. While the page is open, static/js/visit.js tallies what happens (searches, jobs opened, errors...). When the visitor
leaves or switches tab, it sends the tally here and it becomes one line.

There is no visitor or visit ID. A visit can give several notes, so each holds only what is new since the one before:
- visits = notes with part=first; notes can simply be added up;
- each step (typed, searched, results, read, opened) is given once per visit, so counting notes per step gives the
  funnel, and `from`, `on`, `cv`... on every note tell which visits got there.

Only the names and values listed below are accepted, so these notes cannot hold text typed by the visitor.

"Searched:" lines. One per search: its country, how many ads it found, and its job titles and keywords, each with its
number of ads. People can type anything, so only words that several employers use in the ads found are written; the
rest (a name, an email address, a rare title) is only counted, as `unrecognised`.
"""

import logging
from urllib.parse import urlsplit

import regex as re

from .faq import FAQ
from .ranking import contains_term

logger = logging.getLogger(__name__)

# Where visitors come from: a part of the site's address, or of the link's ?ref= or ?utm_source= -> name in the notes
SITES = {
    **{name: name for name in ("google", "bing", "duckduckgo", "ecosia", "yahoo", "baidu", "qwant", "brave", "yandex")},
    **{name: name for name in ("chatgpt", "perplexity", "claude", "gemini", "copilot", "mistral")},
    **{name: name for name in ("linkedin", "facebook", "instagram", "reddit", "ycombinator", "github")},
    **{name: name for name in ("producthunt", "launchtory", "toptool", "howtoreplaceai", "halabi")},
    "openai": "chatgpt", "lnkd": "linkedin", "x": "twitter", "t": "twitter", "twitter": "twitter",
}  # fmt: skip

TIMES = {"under-15s", "15-30s", "30-60s", "1-3min", "over-3min"}
VALUES = {
    "from": {*SITES.values(), "direct", "other"},
    "part": {"first", "later"},
    "steps": {"typed", "searched", "results", "read", "opened"},  # one or more, joined by "+"
    "at": {"form", "waiting", "results"},  # what was on screen when the note was sent
    "stay": TIMES,  # since the page was opened or returned to
    "first_search_after": TIMES,
    "first_open_after": TIMES,  # since the results appeared
    "seen": {"1-10", "11-25", "26-50"},  # the furthest job scrolled to
    # The last search
    "cv": {"yes", "no"},
    "keywords": {"yes", "no"},
    "titles": {"1", "2", "3", "4", "5"},
    "remote_only": {"yes", "no"},  # a country without local job sources
}
COUNTS = {
    "searches", "examples", "cancels", "edits", "cleared", "keywords_opened", "missing_field",
    "widen_month", "widen_country", "widen_titles",
    "found_0", "found_1-9", "found_10-29", "found_30+",
    *(f"wait_{time}" for time in TIMES),
    "failed_titles", "failed_file-type", "failed_refused", "failed_too-large", "failed_limit", "failed_server",
    "failed_network", "script_errors",
    "opened_top", "opened_good", "opened_worth", "opened_long", "read", "more_links",
    *(f"faq_{item['id']}" for item in FAQ),
}  # fmt: skip

EMPLOYERS = 3  # a searched word is written only when the ads of at least this many employers use it

_BOT = re.compile(
    r"bot|crawl|spider|slurp|headless|python|curl|wget|http-client|scrapy|research|preview|lighthouse|validator", re.I
)


def welcome(headers):
    """Notes are kept for people only, and not when their browser asks sites not to track them."""
    agent = headers.get("User-Agent", "")
    return bool(agent) and not _BOT.search(agent) and "1" not in (headers.get("Sec-GPC"), headers.get("DNT"))


def came_from(args, referrer, own_host):
    """The site that led here, as one of the names in SITES, "direct" or "other"; never the full address."""
    try:
        site = args.get("utm_source") or args.get("ref") or urlsplit(referrer or "").hostname or ""
    except ValueError:  # malformed address
        return "other"
    site = site.lower().strip("/ ")
    if not site or site == own_host.split(":")[0]:
        return "direct"
    return next((SITES[part] for part in site.split(".") if part in SITES), "other")


def _accepted(name, value):
    if name in COUNTS:
        return type(value) is int and 0 < value < 1000
    return isinstance(value, str) and name in VALUES and set(value.split("+")) <= VALUES[name]


def record(note, headers):
    """Log a note sent by the page. Anything not listed above is left out, and only counted as `ignored`."""
    if not isinstance(note, dict) or not welcome(headers):
        return
    accepted = {name: value for name, value in note.items() if _accepted(name, value)}
    if "part" not in accepted:
        return
    accepted["on"] = "phone" if "Mobi" in headers.get("User-Agent", "") else "computer"
    if ignored := len(note) - len(accepted) + 1:  # +1: `on` is ours
        accepted["ignored"] = ignored
    logger.info("Visit: %s", " ".join(f"{name}={value}" for name, value in accepted.items()))


def _recognised(terms, jobs, field):
    """{term: number of ads} for the terms that several employers use."""
    ads = {term: [job["company"] for job in jobs if contains_term(job[field], term)] for term in terms}
    return {term: len(companies) for term, companies in ads.items() if len(set(companies)) >= EMPLOYERS}


def record_search(form_input, jobs, headers):
    """Log what was searched, in words common in the (merged) ads found."""
    if not welcome(headers):
        return
    searched = {
        "titles": (form_input["search_terms"], "title"),
        "wanted": (form_input["keywords"], "description"),
        "excluded": (form_input["exclude_keywords"], "description"),
    }
    line, unrecognised = f"country={form_input['country']['code']} found={len(jobs)}", 0
    for name, (terms, field) in searched.items():
        recognised = _recognised(terms, jobs, field)
        unrecognised += len(terms) - len(recognised)
        if recognised:
            line += f' {name}="{", ".join(f"{term} ({ads})" for term, ads in recognised.items())}"'
    logger.info("Searched: %s unrecognised=%s", line, unrecognised)
