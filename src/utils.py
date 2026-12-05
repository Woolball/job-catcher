import csv
import io
import logging
import os
from datetime import UTC, datetime, timedelta
from html import unescape
from urllib.parse import urlparse

import docx
import pandas as pd
import pdfplumber
import regex as re
import stopwordsiso
from langid.langid import LanguageIdentifier, model
from rapidfuzz import process as rf_process
from rapidfuzz.fuzz import ratio
from striprtf.striprtf import rtf_to_text

from config import Config

logger = logging.getLogger(__name__)
lang_identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
DELIMITERS = r"[,;.]+"


class InputError(ValueError):
    """Invalid user input; the message is safe to show to the user."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def preprocess_text(text):
    """Lowercase, keep letters and digits of any script, collapse everything else into single spaces."""
    if not text:
        return ""
    return re.sub(r"[^\p{L}\p{N}]+", " ", text.lower()).strip()


def detect_language(text):
    if not text:
        return None
    lang, confidence = lang_identifier.classify(text[:500])
    return lang if confidence >= 0.3 else None


stopwords_cache = {}


def remove_stopwords(text_list, lang_code, fallback_lang="en"):
    """Remove stopwords from a list of texts based on detected language."""
    if lang_code not in stopwords_cache:
        if lang_code and stopwordsiso.has_lang(lang_code):
            stopwords_cache[lang_code] = set(stopwordsiso.stopwords(lang_code))
        elif stopwordsiso.has_lang(fallback_lang):
            stopwords_cache[lang_code] = set(stopwordsiso.stopwords(fallback_lang))
        else:
            return text_list

    stopwords = stopwords_cache[lang_code]
    return [" ".join(word for word in text.split() if word not in stopwords) for text in text_list]


def split_terms(value):
    """Split a comma/semicolon/period separated field into clean, non-empty, de-duplicated terms."""
    terms = [preprocess_text(term) for term in re.split(DELIMITERS, value or "")]
    return list(dict.fromkeys(t for t in terms if t))


# ---------------------------------------------------------------------------
# CV file handling (entirely in memory; nothing is written to disk)
# ---------------------------------------------------------------------------


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def detect_file_type(data):
    """Identify the document type from its first bytes, ignoring the (untrusted) filename and browser MIME type."""
    if data.startswith(b"%PDF"):
        return "pdf"
    if data.startswith(b"PK\x03\x04"):
        return "docx"  # a ZIP container; python-docx validates that it really is a Word document
    if data.lstrip(b"\xef\xbb\xbf \r\n\t").startswith(b"{\\rtf"):
        return "rtf"
    try:
        data[:4096].decode("utf-8")
        return "txt"
    except UnicodeDecodeError:
        return None


def extract_text_from_pdf(data):
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return " ".join(text for page in pdf.pages if (text := page.extract_text()))


def extract_text_from_docx(data):
    return " ".join(paragraph.text for paragraph in docx.Document(io.BytesIO(data)).paragraphs)


def extract_text_from_rtf(data):
    return rtf_to_text(data.decode("utf-8", errors="replace"))


def extract_text_from_txt(data):
    return data.decode("utf-8", errors="replace")


EXTRACTORS = {
    "pdf": extract_text_from_pdf,
    "docx": extract_text_from_docx,
    "rtf": extract_text_from_rtf,
    "txt": extract_text_from_txt,
}


def extract_cv_text(file_storage):
    """Return preprocessed CV text from an uploaded file, or raise InputError."""
    if not allowed_file(file_storage.filename or ""):
        raise InputError("Unsupported CV file type. Please upload a .pdf, .docx, .rtf or .txt file.")

    data = file_storage.read()
    file_type = detect_file_type(data)
    if file_type is None:
        raise InputError("Unsupported CV file type. Please upload a .pdf, .docx, .rtf or .txt file.")

    try:
        raw_text = EXTRACTORS[file_type](data)
    except Exception:
        logger.warning("Could not read uploaded CV (type=%s)", file_type, exc_info=True)
        raise InputError("We couldn't read that CV file. Please try another format.") from None

    cv_text = " ".join(preprocess_text(raw_text).split()[: Config.CV_TEXT_LIMIT])
    if not cv_text:
        raise InputError("The CV file appears to be empty or unreadable.")
    return cv_text


# ---------------------------------------------------------------------------
# Form validation
# ---------------------------------------------------------------------------


def validate_and_clean_input(form, files):
    """Validate and normalise the search form. Returns a dict, or raises InputError."""
    for field in ("search_terms", "preferred_keywords", "exclude_keywords", "required_keywords", "country", "region"):
        if len(form.get(field, "")) > Config.MAX_FIELD_LENGTH:
            raise InputError("One of the fields is too long.")

    search_terms = split_terms(form.get("search_terms"))
    if not search_terms:
        raise InputError("Please enter at least one job title.")
    if len(search_terms) > Config.MAX_SEARCH_TERMS:
        raise InputError(f"Please enter at most {Config.MAX_SEARCH_TERMS} job titles.")

    country_name, _, country_code = form.get("country", "").strip().rpartition(",")
    country_name, country_code = country_name.strip(), country_code.strip().lower()
    if not country_name or not re.fullmatch(r"[a-z]{2}", country_code):
        raise InputError("Please select a country.")
    region = form.get("region", "").strip().split(",")[0].strip()

    interval = form.get("posted_since", "month")
    if interval not in Config.INTERVAL_MAPPING:
        interval = "month"

    preferred_keywords_pure = split_terms(form.get("preferred_keywords"))
    preferred_keywords = list(set(preferred_keywords_pure + search_terms))
    preferred_keywords += [word for phrase in preferred_keywords for word in phrase.split()]
    preferred_keywords = list(set(preferred_keywords))
    preferred_keywords += preferred_keywords_pure  # the user's own keywords count double

    cv_file = files.get("cv_file")
    cv_text = extract_cv_text(cv_file) if cv_file and cv_file.filename else " ".join(preferred_keywords)

    return {
        "search_terms": search_terms,
        "country": {"name": country_name, "code": country_code},
        "region": region,
        "interval": interval,
        "cv_text": cv_text,
        "preferred_keywords": preferred_keywords,
        "required_keywords": split_terms(form.get("required_keywords")),
        "exclude_keywords": split_terms(form.get("exclude_keywords")),
    }


def dump_ranked_jobs(ranked_jobs_df, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    ranked_jobs_df.to_csv(file_path, quoting=csv.QUOTE_NONNUMERIC, escapechar="\\", index=False)


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

# Google shows "posted" dates in the local language ("3 days ago", "vor 3 Tagen", "il y a 3 jours", ...).
# The word after the number is matched by its start, checked in this order.
_RELATIVE_UNITS = (
    (("minut", "min"), timedelta(minutes=1)),
    (("hour", "hr", "stund", "heure", "ora", "ore", "hora", "uur"), timedelta(hours=1)),
    (("day", "tag", "jour", "giorn", "día", "dia", "dag"), timedelta(days=1)),
    (("week", "woch", "semaine", "settiman", "semana"), timedelta(weeks=1)),
    (("month", "monat", "mois", "mes", "maand"), timedelta(days=30)),
    (("year", "jahr", "année", "an", "año", "ano", "jaar"), timedelta(days=365)),
)
_RELATIVE_PATTERN = re.compile(r"(\d+)\+?\s*([^\W\d_]+)")
_YESTERDAY_WORDS = ("yesterday", "gestern", "hier", "ieri", "ayer", "ontem", "gisteren")


def _relative_offset(text):
    """How long ago a relative date like '3 days ago' or 'vor 2 Wochen' is, or None if it isn't one."""
    if not isinstance(text, str):
        return None
    text = text.lower()
    for number, word in _RELATIVE_PATTERN.findall(text):
        for prefixes, unit in _RELATIVE_UNITS:
            if word.startswith(prefixes):
                return int(number) * unit
    if any(w in text.split() for w in _YESTERDAY_WORDS):
        return timedelta(days=1)
    return None


def find_relative_date(texts):
    """The first item of a list like ['vor 3 Tagen', 'Vollzeit'] that is a relative date, else None."""
    if not isinstance(texts, list):
        return None
    return next((t for t in texts if _relative_offset(t) is not None), None)


def parse_relative_date(text, now=None):
    """Turn relative dates like '3 days ago' or 'vor 2 Wochen' into a datetime. Unknown -> now."""
    now = now or datetime.now(UTC)
    offset = _relative_offset(text)
    return now - offset if offset is not None else now


def devise_date_from_human_readable(jobs_df, human_readable_date_column_name, date_column_name):
    now = datetime.now(UTC)
    jobs_df[date_column_name] = jobs_df[human_readable_date_column_name].apply(lambda t: parse_relative_date(t, now))
    return jobs_df


def filter_jobs_by_date(jobs_df, day_interval, date_column_name):
    cutoff_date = datetime.now(UTC) - timedelta(days=day_interval)
    dates = pd.to_datetime(jobs_df[date_column_name], errors="coerce", utc=True, format="ISO8601")
    return jobs_df[dates >= cutoff_date].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Job post cleaning & de-duplication
# ---------------------------------------------------------------------------


_SECOND_LEVEL = {"co", "com", "ac", "gov", "org", "net", "edu"}
# Query parameters that only track clicks; everything else (often the job ID) is kept
_TRACKING_PARAMS = {"trk", "trackingid", "refid", "from", "src", "source", "ref", "gclid", "fbclid", "ved", "vjs", "tk"}
_BLOCKED = [name.lower() for name in Config.EXCLUDED_JOB_PUBLISHERS]


def extract_domain(url):
    """Readable site name from a URL, e.g. https://www.jobs.co.uk/x -> 'Jobs'."""
    parts = urlparse(url).hostname.split(".") if urlparse(url).hostname else [""]
    if len(parts) >= 3 and parts[-2] in _SECOND_LEVEL and len(parts[-1]) == 2:
        return parts[-3].capitalize()
    return (parts[-2] if len(parts) > 1 else parts[0]).capitalize()


def clean_url(url):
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


def is_blocked_publisher(url):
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


def html_to_text(html):
    """Plain text from a job ad's HTML: tags become spaces, entities are decoded."""
    if not isinstance(html, str):
        return ""
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", unescape(text)).strip()


def tidy_description(text):
    """A job ad's plain text, ready to show: trimmed lines, at most one blank line in a row.

    Some ads arrive with Markdown marks (**bold**, # headings); those are dropped, the words kept.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"(?<!\w)(\*\*|__)(\S(?:.*?\S)?)\1(?!\w)", r"\2", text)
    lines = [re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in text.splitlines()]
    lines = [re.sub(r"^#{1,6}\s+", "", line) for line in lines]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def excerpt(text, limit):
    """At most `limit` characters of `text`, cut at a word boundary and marked with an ellipsis."""
    if not isinstance(text, str):
        return ""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = max(cut.rfind(" "), cut.rfind("\n"))
    if space > limit * 0.8:
        cut = cut[:space]
    return cut.rstrip(" ,;:.-\n") + "…"


def process_job_dataframe(jobs_df):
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
