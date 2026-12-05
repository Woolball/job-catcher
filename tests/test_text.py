from src.text import detect_language, excerpt, html_to_text, preprocess_text, split_terms, tidy_description


def test_preprocess_text_keeps_letters_of_any_script():
    assert preprocess_text("Hello World!! This is a test. 1_23") == "hello world this is a test 1 23"
    assert preprocess_text("Développeur·euse — Zürich") == "développeur euse zürich"
    assert preprocess_text(None) == ""


def test_split_terms_dedupes_and_drops_empty():
    assert split_terms("Software Developer, ;  python engineer;Software developer,,") == [
        "software developer",
        "python engineer",
    ]


def test_html_to_text():
    assert html_to_text(None) == ""
    assert html_to_text("<p>SQL &amp; Python</p><script>x()</script><br>today") == "SQL & Python today"


def test_tidy_description_and_excerpt():
    assert tidy_description(None) == ""
    assert tidy_description(" a \u00a0 b \n\n\n\nc ") == "a b\n\nc"
    assert tidy_description("## Your tasks\n- Plan our **strategy**\n- C# and snake__case, __Apply now__") == (
        "Your tasks\n- Plan our strategy\n- C# and snake__case, Apply now"
    )
    assert excerpt("short", 10) == "short"
    assert excerpt(None, 10) == ""
    cut = excerpt("word " * 400, 1500)
    assert len(cut) <= 1501 and cut.endswith("word…")


def test_detect_language_from_stopwords():
    assert detect_language("we are looking for a data analyst to join our team") == "en"
    assert detect_language("wir suchen eine pflegefachkraft für unser team in berlin") == "de"
    assert detect_language("vi söker en erfaren sjuksköterska till vår avdelning") == "sv"
    assert detect_language("python sql 2024 x") is None  # no stopwords: callers fall back to English
    assert detect_language("") is None
