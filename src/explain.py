"""'Why this matched': the CV words and two-word phrases that also appear in each job ad.

Deliberately cheap: plain set lookups on the preprocessed texts the ranking already uses, so it adds
next to nothing to a search. Terms found in fewer of the returned jobs are shown first, because they
say more about a particular job than words every result shares (often the job title itself).
"""

import math
from itertools import pairwise

from .utils import detect_language, remove_stopwords

MAX_TERMS = 5
MIN_WORD_LENGTH = 3  # for a word on its own; inside a phrase two letters are enough ("ux design")

# Words found in most CVs and job ads alike: true matches, but they explain nothing on their own.
# They still count inside phrases ("project management").
GENERIC_WORDS = {
    "ability", "career", "company", "excellent", "experience", "experienced", "good", "great", "job", "knowledge",
    "management", "new", "opportunity", "position", "project", "projects", "responsibilities", "responsible",
    "role", "skill", "skills", "strong", "team", "teams", "work", "worked", "working", "year", "years",
}  # fmt: skip


def _is_word(word, min_length=MIN_WORD_LENGTH):
    return len(word) >= min_length and not word.isdigit()


def _terms(words):
    """The telling words and two-word phrases of a list of words."""
    terms = {w for w in words if _is_word(w) and w not in GENERIC_WORDS}
    terms.update(
        f"{a} {b}"
        for a, b in pairwise(words)
        if a != b and _is_word(a, 2) and _is_word(b, 2) and not (a in GENERIC_WORDS and b in GENERIC_WORDS)
    )
    return terms


def matched_terms(cv_text, job_texts, max_terms=MAX_TERMS):
    """For each job text, up to `max_terms` CV terms found in it, most distinctive first.

    Both `cv_text` and `job_texts` are preprocessed text (lowercase words separated by spaces).
    Stopwords are removed using the CV's language, as the ranking does.
    """
    if not cv_text or not job_texts:
        return [[] for _ in job_texts]

    language = detect_language(cv_text)
    cv_clean, *jobs_clean = remove_stopwords([cv_text, *[text or "" for text in job_texts]], language)
    cv_terms = _terms(cv_clean.split())
    found = [cv_terms & _terms(text.split()) for text in jobs_clean]

    # In how many of these jobs each term appears: rarer terms are more telling
    frequency = {}
    for terms in found:
        for term in terms:
            frequency[term] = frequency.get(term, 0) + 1
    total = len(found)

    def weight(term):
        rarity = math.log((total + 1) / frequency[term])
        return rarity + (0.5 if " " in term else 0.0)  # phrases are more specific than single words

    results = []
    for terms in found:
        chosen = []
        for term in sorted(terms, key=lambda t: (-weight(t), t)):
            if " " in term:  # a phrase replaces the single words it contains
                chosen = [c for c in chosen if c not in term.split()]
            elif any(term in c.split() for c in chosen if " " in c):
                continue  # this word is already shown inside a phrase
            chosen.append(term)
            if len(chosen) == max_terms:
                break
        results.append(chosen)
    return results
