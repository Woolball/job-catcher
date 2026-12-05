import numpy as np

from src.ranking import (
    calculate_keyword_scores,
    calculate_semantic_scores,
    calculate_tfidf_scores,
    calculate_title_scores,
    centre_by_language,
    rank_job_descriptions,
)

JOBS = [
    {
        "title": "python developer",
        "description": "python developer building backend services with django and postgresql",
    },
    {"title": "pastry chef", "description": "pastry chef baking bread croissants and cakes in a busy bakery"},
    {"title": "data engineer", "description": "data engineer building python data pipelines with sql and airflow"},
]
CV = "experienced python developer backend services django sql data pipelines"


def test_keyword_scores():
    assert calculate_keyword_scores(["python", "developer"], ["python developer", "java developer"]) == [1.0, 0.5]
    assert calculate_keyword_scores([], ["anything"]) == [0.0]


def test_title_scores_need_a_searched_title_in_the_job_title():
    titles = ["senior python developer", "developer advocate", "pythonista"]
    assert calculate_title_scores(["python developer"], titles) == [1.0, 0.0, 0.0]
    assert calculate_title_scores(["chef", "advocate"], titles) == [0.0, 1.0, 0.0]
    assert calculate_title_scores([], titles) == [0.0, 0.0, 0.0]


def test_centre_by_language_lines_up_each_language_and_keeps_its_order():
    centred = centre_by_language([0.5, 0.6, 0.2, 0.3], ["en", "en", "de", "de"], min_group=2)
    assert np.allclose(centred, [0.35, 0.45, 0.35, 0.45])
    assert np.allclose(centre_by_language([0.1, 0.4], [None, None], min_group=2), [0.1, 0.4])


def test_centre_by_language_leaves_small_groups_alone():
    centred = centre_by_language([0.5, 0.6, 0.7, 0.2], ["en", "en", "en", "de"], min_group=2)
    assert np.allclose(centred, [0.45, 0.55, 0.65, 0.2])  # the lone German ad is not moved to the middle


def test_searched_title_in_job_title_ranks_higher():
    jobs = [
        {"title": "sales assistant", "description": "python developer wanted"},
        {"title": "python developer", "description": "python"},
    ]
    ranked = rank_job_descriptions(jobs, "python developer", ["python"], search_terms=["python developer"])
    assert ranked[0]["title"] == "python developer"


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
    ranked = rank_job_descriptions(JOBS, CV, ["python", "developer"])
    assert ranked[-1]["title"] == "pastry chef"
    scores = [job["combined_score"] for job in ranked]
    assert scores == sorted(scores, reverse=True)
    assert {job["tier"] for job in ranked} <= {"High match", "Mid match", "Tiny maybe", "Low match"}
    assert "combined_score" not in JOBS[0]  # the input jobs are left untouched


def test_rank_applies_exclusions_and_handles_empty_results():
    ranked = rank_job_descriptions(JOBS, CV, ["python"], exclude_keywords=["chef"])
    assert "pastry chef" not in {job["title"] for job in ranked}
    assert rank_job_descriptions(JOBS, CV, ["python"], exclude_keywords=["python", "chef"]) == []


def test_keywords_match_whole_words_only():
    text = "javascript developer for an international team"
    assert calculate_keyword_scores(["java", "intern"], [text]) == [0.0]
    assert calculate_keyword_scores(["javascript", "international team"], [text]) == [1.0]
    jobs = [{"title": "a", "description": "international role"}, {"title": "b", "description": "intern role"}]
    kept = rank_job_descriptions(jobs, "role", ["role"], exclude_keywords=["intern"])
    assert [job["description"] for job in kept] == ["international role"]


def test_tiers_follow_rank_within_the_search():
    from src.ranking import assign_tiers

    tiers = assign_tiers([0.9 - i / 100 for i in range(20)])
    assert tiers[:2] == ["High match"] * 2 and tiers[2] == "Mid match"
    assert tiers[-1] == "Low match" and assign_tiers([]) == []
    assert assign_tiers([0.5, 0.5, 0.5]) == ["High match"] * 3  # ties share the better tier


def test_large_result_sets_are_preselected_by_word_match():
    jobs = [{"title": "x", "description": d} for d in ["pastry chef", "python developer"] * 2 + ["pastry chef"]]
    ranked = rank_job_descriptions(jobs, CV, ["python"], max_jobs=2)
    assert len(ranked) == 2 and {job["description"] for job in ranked} == {"python developer"}


def test_rank_skips_invalid_input():
    assert rank_job_descriptions([], CV, []) == []
    assert rank_job_descriptions(JOBS, "", []) == JOBS  # no CV text: nothing to rank by
