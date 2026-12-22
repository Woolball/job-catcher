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
    assert {job["tier"] for job in ranked} <= {"Top match", "Good match", "Worth a look", "Long shot"}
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
    assert tiers[:2] == ["Top match"] * 2 and tiers[2] == "Good match"
    assert tiers[-1] == "Long shot" and assign_tiers([]) == []
    assert assign_tiers([0.5, 0.5, 0.5]) == ["Top match"] * 3  # ties share the better tier


def test_large_result_sets_are_preselected_by_word_match():
    jobs = [{"title": "x", "description": d} for d in ["pastry chef", "python developer"] * 2 + ["pastry chef"]]
    ranked = rank_job_descriptions(jobs, CV, ["python"], max_jobs=2)
    assert len(ranked) == 2 and {job["description"] for job in ranked} == {"python developer"}


def test_rank_skips_invalid_input():
    assert rank_job_descriptions([], CV, []) == []
    assert rank_job_descriptions(JOBS, "", []) == JOBS  # no CV text: nothing to rank by


def test_embedding_cache_gives_identical_scores():
    from src.ranking import EmbeddingCache, get_embedder

    embedder = get_embedder()
    texts = ["data engineer building python pipelines", "pastry chef baking bread", "nurse in a busy hospital ward"]
    original, embedder.cache = embedder.cache, EmbeddingCache(0)  # no cache: every text goes through the model
    try:
        uncached = embedder.embed(texts, 508)
        embedder.cache = EmbeddingCache(100)
        first = embedder.embed(texts, 508)
        hits_before = embedder.cache.hits
        again = embedder.embed(texts[::-1] + texts[:1], 508)  # other order, a repeat, all from the cache
    finally:
        embedder.cache = original
    assert np.array_equal(first, uncached)
    assert np.array_equal(again, np.vstack([uncached[::-1], uncached[:1]]))
    assert hits_before == 0


def test_ranking_twice_gives_identical_scores_from_the_cache():
    from src.ranking import EmbeddingCache, get_embedder

    embedder = get_embedder()
    original, embedder.cache = embedder.cache, EmbeddingCache(100)
    try:
        first = rank_job_descriptions(JOBS, CV, ["python"])
        second = rank_job_descriptions(JOBS[::-1], CV, ["python"])
        assert embedder.cache.hits == len(JOBS)
    finally:
        embedder.cache = original
    by_title = {job["title"]: job["combined_score"] for job in second}
    assert all(by_title[job["title"]] == job["combined_score"] for job in first)


def test_embedding_cache_tells_texts_and_lengths_apart():
    from src.ranking import EmbeddingCache

    assert EmbeddingCache.key("python developer", 508) != EmbeddingCache.key("python developer", 1016)
    assert EmbeddingCache.key("python developer", 508) != EmbeddingCache.key("python developers", 508)
    assert EmbeddingCache.key("python developer", 508) == EmbeddingCache.key("python developer", 508)


def test_embedding_cache_is_bounded_and_forgets_least_recently_used():
    from src.ranking import EmbeddingCache

    cache = EmbeddingCache(3)
    for name in "abc":
        cache.put(name, np.full(4, ord(name)))
    cache.get("a")  # "a" is now the most recently used, so "b" goes first
    cache.put("d", np.ones(4))
    assert len(cache) == 3 and cache.get("b") is None and cache.get("a") is not None
    vector = cache.get("d")
    assert vector.dtype == np.float32 and not vector.flags.writeable  # callers can't corrupt the cache
    off = EmbeddingCache(0)
    off.put("x", np.ones(4))
    assert len(off) == 0


def test_embedding_cache_is_thread_safe():
    from concurrent.futures import ThreadPoolExecutor

    from src.ranking import EmbeddingCache

    cache = EmbeddingCache(50)

    def worker(seed):
        rng = np.random.default_rng(seed)
        for _ in range(2000):
            key = int(rng.integers(200))
            if rng.random() < 0.5:
                cache.put(key, np.full(8, key))
            elif (vector := cache.get(key)) is not None:
                assert (vector == key).all()  # never another key's vector
        return True

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(worker, range(8)))
    assert len(cache) <= 50


def test_parallel_searches_get_the_same_embeddings():
    from concurrent.futures import ThreadPoolExecutor

    from src.ranking import EmbeddingCache, get_embedder

    embedder = get_embedder()
    texts = [f"software engineer number {i} working with python and sql" for i in range(6)]
    original, embedder.cache = embedder.cache, EmbeddingCache(0)
    try:
        expected = embedder.embed(texts, 508)
        embedder.cache = EmbeddingCache(4)  # smaller than the texts: entries are evicted while in use
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: embedder.embed(texts, 508), range(8)))
    finally:
        embedder.cache = original
    assert all(np.array_equal(r, expected) for r in results)


def test_cvs_are_never_cached():
    from src.ranking import CV_MAX_TOKENS, EmbeddingCache, get_embedder

    embedder = get_embedder()
    original, embedder.cache = embedder.cache, EmbeddingCache(100)
    try:
        rank_job_descriptions(JOBS, CV, ["python"])
        assert len(embedder.cache) == len(JOBS)
        assert embedder.cache.get(EmbeddingCache.key(embedder.cv_prefix + CV, CV_MAX_TOKENS)) is None
    finally:
        embedder.cache = original
