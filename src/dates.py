"""Job posting dates: relative dates such as '3 days ago' or 'vor 2 Wochen', and filtering by age."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import regex as re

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


def find_relative_date(texts: object) -> str | None:
    """The first item of a list like ['vor 3 Tagen', 'Vollzeit'] that is a relative date, else None."""
    if not isinstance(texts, list):
        return None
    return next((t for t in texts if _relative_offset(t) is not None), None)


def parse_relative_date(text: object, now: datetime | None = None) -> datetime:
    """Turn relative dates like '3 days ago' or 'vor 2 Wochen' into a datetime. Unknown -> now."""
    now = now or datetime.now(UTC)
    offset = _relative_offset(text)
    return now - offset if offset is not None else now


def filter_jobs_by_date(jobs_df: pd.DataFrame, day_interval: int, date_column_name: str) -> pd.DataFrame:
    cutoff_date = datetime.now(UTC) - timedelta(days=day_interval)
    dates = pd.to_datetime(jobs_df[date_column_name], errors="coerce", utc=True, format="ISO8601")
    return jobs_df[dates >= cutoff_date].reset_index(drop=True)
