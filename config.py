import os

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _int(name, default):
    return int(os.getenv(name, default))


class Config:
    TEMPLATE_FOLDER = os.path.join(BASE_DIR, "templates")
    STATIC_FOLDER = os.path.join(BASE_DIR, "static")
    DATA_FOLDER = os.path.join(BASE_DIR, "data")

    # --- Input limits ---
    MAX_CONTENT_LENGTH = 2 * 1024 * 1024  # 2 MB upload limit (enforced by Flask)
    ALLOWED_EXTENSIONS = {"txt", "pdf", "docx", "rtf"}
    CV_TEXT_LIMIT = 2000  # keep the first 2000 words of a CV
    MAX_SEARCH_TERMS = _int("MAX_SEARCH_TERMS", 5)  # each job title costs paid API calls
    MAX_FIELD_LENGTH = 500  # characters per text field

    # --- Results ---
    RESULTS_WANTED = 50
    NUM_SEARCH_PAGES = _int("NUM_SEARCH_PAGES", 5)
    INTERVAL_MAPPING = {"month": 30, "week": 7, "3days": 3, "today": 1}
    # Low-quality or spammy job boards, matched against the link's domain
    EXCLUDED_JOB_PUBLISHERS = [
        "Trabajo", "BeBee", "Learn4Good", "Joinrs", "Emprego", "Jobilize", "Turtle5", "Karkidi", "Jooble",
        "Jobgether", "Grabjobs", "Job7", "Expertini", "Clickajobs", "Jobijoba", "Sercanto", "Pangian", "Workpool",
        "123suisse", "Praktikumsstelle", "Meritocracy", "Jobswitzerlands", "Theladders", "Teamblind", "Mysmartpros",
        "Yulys", "Peacefulponderosacabin", "Mediabistro", "Otta", "Welcometothejungle", "Searchremotely", "176.232",
        "allboardsolutions", "grstudy1", "infinityfreeapp", "919usa", "techfetch", "allexamsolution", "joinrise",
        "jobbio", "lazyapply", "theorg",
    ]  # fmt: skip

    # Write each ranked result set to data/dump_search.csv (local debugging only; never enable in production)
    DUMP_RESULTS = os.getenv("DUMP_RESULTS", "false").lower() == "true"
    DUMP_FILE_NAME = os.path.join(DATA_FOLDER, "dump_search.csv")

    # --- Job retrieval ---
    FETCHER_NAME = os.getenv("FETCHER", "serpapi").lower()
    HTTP_TIMEOUT_SECONDS = _int("HTTP_TIMEOUT_SECONDS", 20)

    SERP_API_URL = os.getenv("SERP_API_URL", "https://serpapi.com/search.json")
    SERP_API_KEY = os.getenv("SERP_API_KEY", "")
    # Hard ceiling on paid SerpAPI calls per UTC day, protecting the monthly quota from abuse
    SERPAPI_DAILY_CALL_LIMIT = _int("SERPAPI_DAILY_CALL_LIMIT", 300)

    JSEARCH_API_URL = os.getenv("JSEARCH_API_URL", "https://jsearch.p.rapidapi.com/search")
    JSEARCH_API_KEY = os.getenv("JSEARCH_API_KEY", "")
    JSEARCH_API_HOST = os.getenv("JSEARCH_API_HOST", "jsearch.p.rapidapi.com")
    JSEARCH_API_RATE_LIMIT_CALLS = _int("JSEARCH_API_RATE_LIMIT_CALLS", 5)
    JSEARCH_API_RATE_LIMIT_PERIOD = float(os.getenv("JSEARCH_API_RATE_LIMIT_PERIOD", 1))

    # --- Cache & rate limiting (Redis optional; falls back to in-process memory) ---
    REDIS_HOST = os.getenv("REDIS_HOST", "")
    REDIS_PORT = _int("REDIS_PORT", 6379)
    CACHE_TTL_SECONDS = _int("CACHE_TTL_SECONDS", 6 * 3600)
    SEARCH_RATE_LIMIT = os.getenv("SEARCH_RATE_LIMIT", "10 per minute;60 per day")

    @classmethod
    def redis_url(cls):
        return f"redis://{cls.REDIS_HOST}:{cls.REDIS_PORT}/0" if cls.REDIS_HOST else None

    @classmethod
    def validate(cls):
        """Fail fast at startup when the selected fetcher is missing its credentials."""
        required = {"serpapi": ("SERP_API_KEY", cls.SERP_API_KEY), "jsearch": ("JSEARCH_API_KEY", cls.JSEARCH_API_KEY)}
        if cls.FETCHER_NAME in required:
            name, value = required[cls.FETCHER_NAME]
            if not value:
                raise RuntimeError(f"Environment variable {name} is required when FETCHER={cls.FETCHER_NAME}.")
