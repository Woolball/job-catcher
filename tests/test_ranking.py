import numpy as np
import pandas as pd

from src.ranking import (
    calculate_keyword_scores,
    calculate_semantic_scores,
    calculate_tfidf_scores,
    rank_job_descriptions,
)

JOBS = pd.DataFrame(
    {
        "title": ["python developer", "pastry chef", "data engineer"],
        "description": [
            "python developer building backend services with django and postgresql",
            "pastry chef baking bread croissants and cakes in a busy bakery",
            "data engineer building python data pipelines with sql and airflow",
        ],
    }
)
CV = "experienced python developer backend services django sql data pipelines"


def test_keyword_scores():
    assert calculate_keyword_scores(["python", "developer"], ["python developer", "java developer"]) == [1.0, 0.5]
    assert calculate_keyword_scores([], ["anything"]) == [0.0]


def test_tfidf_scores():
    scores = calculate_tfidf_scores("python developer", ["python developer", "pastry chef"])
    assert len(scores) == 2 and scores[0] > scores[1]
    assert np.allclose(calculate_tfidf_scores("python developer", ["python developer"]), [1.0])
    assert len(calculate_tfidf_scores("python", [])) == 0


def test_semantic_scores_prefer_related_text():
    scores = calculate_semantic_scores("software engineer", ["backend software developer", "pastry chef"])
    assert scores[0] > scores[1]
    assert calculate_semantic_scores("", ["x"]) == [0.0]


def test_rank_orders_relevant_jobs_first():
    ranked = rank_job_descriptions(JOBS.copy(), CV, ["python", "developer"])
    assert list(ranked["title"])[-1] == "pastry chef"
    assert ranked["combined_score"].is_monotonic_decreasing
    assert set(ranked["tier"].astype(str)) <= {"High match", "Mid match", "Tiny maybe", "Low match"}


def test_rank_applies_exclusions_and_handles_empty_results():
    ranked = rank_job_descriptions(JOBS.copy(), CV, ["python"], exclude_keywords=["chef"])
    assert "pastry chef" not in set(ranked["title"])
    assert rank_job_descriptions(JOBS.copy(), CV, ["python"], exclude_keywords=["python", "chef"]).empty


def test_keywords_match_whole_words_only():
    text = "javascript developer for an international team"
    assert calculate_keyword_scores(["java", "intern"], [text]) == [0.0]
    assert calculate_keyword_scores(["javascript", "international team"], [text]) == [1.0]
    jobs = pd.DataFrame({"title": ["a", "b"], "description": ["international role", "intern role"]})
    kept = rank_job_descriptions(jobs, "role", ["role"], exclude_keywords=["intern"])
    assert list(kept["description"]) == ["international role"]


def test_tiers_follow_rank_within_the_search():
    from src.ranking import assign_tiers

    tiers = assign_tiers([0.9 - i / 100 for i in range(20)])
    assert tiers[:2] == ["High match"] * 2 and tiers[2] == "Mid match"
    assert tiers[-1] == "Low match" and assign_tiers([]) == []
    assert assign_tiers([0.5, 0.5, 0.5]) == ["High match"] * 3  # ties share the better tier


def test_large_result_sets_are_preselected_by_word_match():
    jobs = pd.DataFrame({"title": ["x"] * 5, "description": ["python developer"] * 2 + ["pastry chef"] * 3})
    ranked = rank_job_descriptions(jobs, CV, ["python"], max_jobs=2)
    assert len(ranked) == 2 and set(ranked["description"]) == {"python developer"}


def test_rank_skips_invalid_input():
    assert rank_job_descriptions(pd.DataFrame(columns=["description"]), CV, []).empty
    no_desc = pd.DataFrame({"title": ["x"]})
    assert rank_job_descriptions(no_desc, CV, []).equals(no_desc)
