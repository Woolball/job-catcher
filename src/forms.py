"""Validating and normalising the search form."""

from collections.abc import Mapping
from typing import Any

import regex as re
from werkzeug.datastructures import FileStorage

from config import Config

from .cv import extract_cv_text
from .errors import InputError
from .text import split_terms


def validate_and_clean_input(form: Mapping[str, str], files: Mapping[str, FileStorage]) -> dict[str, Any]:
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
        "keywords": preferred_keywords_pure,
        "preferred_keywords": preferred_keywords,
        "required_keywords": split_terms(form.get("required_keywords")),
        "exclude_keywords": split_terms(form.get("exclude_keywords")),
    }
