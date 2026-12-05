"""Job fetchers. Each module exposes `async def fetch_jobs(search_terms, country, location, interval) -> DataFrame`."""


class QuotaExceeded(RuntimeError):
    """The daily budget of paid API calls is used up."""
