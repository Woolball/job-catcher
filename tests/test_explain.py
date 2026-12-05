from src.explain import matched_terms

CV = "senior data analyst skilled in sql python tableau and stakeholder management"


def test_finds_cv_words_and_phrases_in_each_job():
    jobs = [
        "data analyst wanted sql and tableau dashboards",
        "chef wanted for our kitchen",
    ]
    terms = matched_terms(CV, jobs)
    assert set(terms[0]) >= {"sql", "tableau"}
    assert "data analyst" in terms[0]
    assert "data" not in terms[0] and "analyst" not in terms[0]  # shown inside the phrase instead
    assert terms[1] == []


def test_rarer_terms_come_first_and_list_is_capped():
    jobs = [
        "data analyst python sql tableau stakeholder management senior",
        "data analyst python",
        "data analyst python",
    ]
    terms = matched_terms(CV, jobs, max_terms=3)
    assert len(terms[0]) == 3
    assert "python" not in terms[0]  # every job has it, so it says little about this one
    assert terms[1] == ["data analyst", "python"]


def test_ignores_stopwords_short_words_and_numbers():
    terms = matched_terms("the and of sql 2024 go", ["the and of sql 2024 go"])
    assert terms == [["sql"]]


def test_generic_words_count_only_inside_phrases():
    cv = "5 years experience ux design reporting strong skills"
    terms = matched_terms(cv, ["we need ux design experience and strong skills over years"])
    assert terms == [["ux design"]]


def test_empty_inputs():
    assert matched_terms("", ["data analyst"]) == [[]]
    assert matched_terms(CV, []) == []
    assert matched_terms(CV, [None]) == [[]]
