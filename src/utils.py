import csv
import io
import logging
import os
from datetime import UTC, datetime, timedelta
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

_RELATIVE_UNITS = {
    "minute": timedelta(minutes=1),
    "min": timedelta(minutes=1),
    "hour": timedelta(hours=1),
    "hr": timedelta(hours=1),
    "day": timedelta(days=1),
    "week": timedelta(weeks=1),
    "month": timedelta(days=30),
    "year": timedelta(days=365),
}
_RELATIVE_PATTERN = re.compile(r"(\d+)\+?\s*(minute|min|hour|hr|day|week|month|year)s?\b", re.IGNORECASE)


def parse_relative_date(text, now=None):
    """Turn English relative dates like '3 days ago' or '1 week ago' into a datetime. Unknown -> now."""
    now = now or datetime.now(UTC)
    if not isinstance(text, str):
        return now
    match = _RELATIVE_PATTERN.search(text)
    if match:
        return now - int(match.group(1)) * _RELATIVE_UNITS[match.group(2).lower()]
    if "yesterday" in text.lower():
        return now - timedelta(days=1)
    return now


def devise_date_from_human_readable(jobs_df, human_readable_date_column_name, date_column_name):
    now = datetime.now(UTC)
    jobs_df[date_column_name] = jobs_df[human_readable_date_column_name].apply(lambda t: parse_relative_date(t, now))
    return jobs_df


def filter_jobs_by_date(jobs_df, day_interval, date_column_name):
    cutoff_date = datetime.now(UTC) - timedelta(days=day_interval)
    dates = pd.to_datetime(jobs_df[date_column_name], errors="coerce", utc=True)
    return jobs_df[dates >= cutoff_date].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Job post cleaning & de-duplication
# ---------------------------------------------------------------------------


def extract_domain(url):
    """Extracts the domain name from a URL."""
    parts = urlparse(url).netloc.split(".")
    return (parts[-2] if len(parts) > 1 else parts[0]).capitalize()


def clean_url(url):
    """Removes query parameters and unnecessary subdomains from the URL."""
    parsed_url = urlparse(url)
    # Handle Indeed and Talent sites, preserving the first query parameter
    if "indeed" in parsed_url.netloc or "talent" in parsed_url.netloc:
        query_params = parsed_url.query.split("&")
        first_param = query_params[0] if query_params else ""
        base_url = f"{parsed_url.scheme}://{parsed_url.netloc}{parsed_url.path}"
        return f"{base_url}?{first_param}" if first_param else base_url
    # Check if the domain is LinkedIn and remove subdomains like 'ch.'
    if "linkedin" in parsed_url.netloc:
        netloc_parts = parsed_url.netloc.split(".")
        if len(netloc_parts) > 2:  # Remove subdomain if it exists
            netloc = ".".join(netloc_parts[-2:])  # Keep only the main domain and TLD
            return f"{parsed_url.scheme}://{netloc}{parsed_url.path}"
    # For other URLs, simply remove query parameters
    return url.split("?")[0]


def process_job_dataframe(jobs_df):
    if not jobs_df.empty:
        # Format date and preprocess columns
        dates = pd.to_datetime(jobs_df["date_posted"], errors="coerce", utc=True)
        jobs_df["date_posted"] = dates.fillna(pd.Timestamp.now(tz="UTC")).dt.strftime("%b %d")
        jobs_df["display_title"] = jobs_df["title"].fillna("").replace("", "Unknown").str.strip()
        jobs_df["display_company"] = jobs_df["company"].fillna("").replace("", "Unknown").str.strip().str.title()
        jobs_df["title"] = jobs_df["display_title"].apply(preprocess_text)
        jobs_df["description"] = jobs_df["description"].fillna("").apply(preprocess_text)
        jobs_df["description"] = (jobs_df["title"] + " " + jobs_df["description"]).str.strip()
        jobs_df["company"] = jobs_df["display_company"].apply(preprocess_text)

        # Add first word of company for fuzzy matching
        jobs_df["first_word_company"] = jobs_df["display_company"].str.split().str[0].apply(preprocess_text)

        # Precompute fuzzy matches for title and first_word_company
        jobs_df["merge_key"] = jobs_df["title"] + " " + jobs_df["first_word_company"]
        merge_groups = {}
        visited_indices = set()

        for idx, row in jobs_df.iterrows():
            if idx in visited_indices:
                continue

            # Find close matches using rapidfuzz
            matches = rf_process.extract(row["merge_key"], jobs_df["merge_key"].tolist(), scorer=ratio, score_cutoff=80)

            # Collect indices of matching rows
            matched_indices = [match[2] for match in matches if match[2] != idx]
            visited_indices.update(matched_indices)

            # Add current index to group
            group_indices = [idx] + matched_indices
            merge_groups[idx] = group_indices

        # Consolidate rows based on merge groups
        consolidated_rows = []
        seen_indices = set()
        for group_idx, indices in merge_groups.items():
            if any(idx in seen_indices for idx in indices):
                continue

            # Mark all indices in the group as seen
            seen_indices.update(indices)

            # Combine apply options from all group members
            combined_apply_options = []
            for idx in indices:
                options = jobs_df.loc[idx, "apply_options"]
                if isinstance(options, list):
                    combined_apply_options.extend(options)

            # Remove duplicate options by apply_link
            combined_apply_links = list(
                {clean_url(o["apply_link"]) for o in combined_apply_options if isinstance(o.get("apply_link"), str)}
            )

            # Consolidate row (keep the first row as base)
            base_row = jobs_df.loc[group_idx].copy()
            base_row["apply_links"] = combined_apply_links
            consolidated_rows.append(base_row)

        # Create new DataFrame from consolidated rows
        jobs_df = pd.DataFrame(consolidated_rows)

        # Drop the temporary columns
        jobs_df = jobs_df.drop(columns=["first_word_company", "merge_key"], errors="ignore")

        # Generate the links column
        jobs_df["apply_options"] = jobs_df["apply_links"].apply(
            lambda links: (
                [
                    {"publisher": extract_domain(link), "apply_link": link}
                    for link in links
                    if isinstance(link, str)
                    and link.lower().startswith(("https://", "http://"))  # never pass on javascript: or data: links
                    and not any(
                        excluded in link.lower() for excluded in [s.lower() for s in Config.EXCLUDED_JOB_PUBLISHERS]
                    )  # exclude crappy job links
                ]
                if isinstance(links, list)
                else []
            )
        )

        # Drop rows where `apply_options` is an empty list
        jobs_df = jobs_df[jobs_df["apply_options"].apply(len) > 0].reset_index(drop=True)

        # Drop intermediate columns
        jobs_df = jobs_df.drop(columns=["first_word_company", "merge_key"], errors="ignore")

    return jobs_df
