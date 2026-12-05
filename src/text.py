"""Text helpers: normalising words for matching, language and stopwords, and job-ad text for display."""

from html import unescape

import regex as re
import stopwordsiso
from langid.langid import LanguageIdentifier, model

lang_identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
DELIMITERS = r"[,;.]+"


def preprocess_text(text: str | None) -> str:
    """Lowercase, keep letters and digits of any script, collapse everything else into single spaces."""
    if not text:
        return ""
    return re.sub(r"[^\p{L}\p{N}]+", " ", text.lower()).strip()


def detect_language(text: str | None) -> str | None:
    if not text:
        return None
    lang, confidence = lang_identifier.classify(text[:500])
    return lang if confidence >= 0.3 else None


stopwords_cache: dict[str | None, set[str]] = {}


def remove_stopwords(text_list: list[str], lang_code: str | None, fallback_lang: str = "en") -> list[str]:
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


def split_terms(value: str | None) -> list[str]:
    """Split a comma/semicolon/period separated field into clean, non-empty, de-duplicated terms."""
    terms = [preprocess_text(term) for term in re.split(DELIMITERS, value or "")]
    return list(dict.fromkeys(t for t in terms if t))


def html_to_text(html: object) -> str:
    """Plain text from a job ad's HTML: tags become spaces, entities are decoded."""
    if not isinstance(html, str):
        return ""
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", unescape(text)).strip()


def tidy_description(text: object) -> str:
    """A job ad's plain text, ready to show: trimmed lines, at most one blank line in a row.

    Some ads arrive with Markdown marks (**bold**, # headings); those are dropped, the words kept.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"(?<!\w)(\*\*|__)(\S(?:.*?\S)?)\1(?!\w)", r"\2", text)
    lines = [re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in text.splitlines()]
    lines = [re.sub(r"^#{1,6}\s+", "", line) for line in lines]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def excerpt(text: object, limit: int) -> str:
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
