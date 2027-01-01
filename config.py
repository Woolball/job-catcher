import logging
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
    # Ranking is the slow, memory-hungry step: beyond this many jobs, only the best word matches get ranked fully
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "minilm-int8")  # see src/ranking.py EMBEDDING_MODELS
    MAX_CONCURRENT_RANKINGS = _int("MAX_CONCURRENT_RANKINGS", 1)  # searches waiting run their ranking in turn
    MAX_JOBS_TO_RANK = _int("MAX_JOBS_TO_RANK", 150)
    # Embeddings of job ads kept in memory for ads seen again (about 1.8 KB each: 2000 = ~3.4 MB); 0 turns it off
    EMBEDDING_CACHE_SIZE = _int("EMBEDDING_CACHE_SIZE", 2000)
    NUM_SEARCH_PAGES = _int("NUM_SEARCH_PAGES", 5)  # SerpApi pages (10 jobs each, 1 paid call each) per title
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
    # Job sources, in src/fetchers/. Each only runs for the countries it covers; failures are isolated.
    SOURCES = [
        s.strip()
        for s in os.getenv("SOURCES", "serpapi,adzuna,thejobsapi,jobtech,bundesagentur,jobicy").split(",")
        if s.strip()
    ]
    SOURCE_TIMEOUT_SECONDS = _int("SOURCE_TIMEOUT_SECONDS", 25)
    HTTP_TIMEOUT_SECONDS = _int("HTTP_TIMEOUT_SECONDS", 20)

    SERP_API_URL = os.getenv("SERP_API_URL", "https://serpapi.com/search.json")
    SERP_API_KEY = os.getenv("SERP_API_KEY", "")
    # Free plan: 250 searches/month plus prepaid extra credits. 50/day keeps a bot from draining the credits;
    # past it, searches continue with the free sources.
    SERPAPI_DAILY_CALL_LIMIT = _int("SERPAPI_DAILY_CALL_LIMIT", 100)

    # Free key from https://developer.adzuna.com (the adzuna source is skipped without it)
    ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
    ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")

    # Paid key with a free trial, from https://thejobsapi.com/sign-up (skipped without it)
    THEJOBSAPI_KEY = os.getenv("THEJOBSAPI_KEY", "").strip()  # sent as a header: no stray line break
    # Countries to ask it for (two-letter codes): those in the plan, as others are refused. Monthly plans list these five.
    THEJOBSAPI_COUNTRIES = {
        c.strip().lower() for c in os.getenv("THEJOBSAPI_COUNTRIES", "us,ca,gb,au,de").split(",") if c.strip()
    }
    # Every job returned and every request counts against the plan. These defaults keep a month inside the
    # smallest plan (10,000 jobs and 5,000 requests); past either, searches continue with the other sources.
    THEJOBSAPI_DAILY_JOB_LIMIT = _int("THEJOBSAPI_DAILY_JOB_LIMIT", 300)
    THEJOBSAPI_DAILY_CALL_LIMIT = _int("THEJOBSAPI_DAILY_CALL_LIMIT", 150)

    # Optional error reports to Sentry (src/monitoring.py); off when empty
    SENTRY_DSN = os.getenv("SENTRY_DSN", "")

    # --- Cache & rate limiting (Redis optional; falls back to in-process memory) ---
    REDIS_HOST = os.getenv("REDIS_HOST", "")
    REDIS_PORT = _int("REDIS_PORT", 6379)
    CACHE_TTL_SECONDS = _int("CACHE_TTL_SECONDS", 12 * 3600)
    SEARCH_RATE_LIMIT = os.getenv("SEARCH_RATE_LIMIT", "10 per minute;60 per day")

    @classmethod
    def redis_url(cls):
        return f"redis://{cls.REDIS_HOST}:{cls.REDIS_PORT}/0" if cls.REDIS_HOST else None

    @classmethod
    def validate(cls):
        """Warn at startup about sources that cannot work."""
        if "serpapi" in cls.SOURCES and not cls.SERP_API_KEY:
            logging.getLogger(__name__).error("SERP_API_KEY is not set: Google Jobs results are disabled")
