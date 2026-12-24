# Job sources

Job Catcher gets its jobs from several job-search services ("sources"). This page lists each one, what it covers, what to watch out for, and how to add a new one.

Each source is one module in [`src/fetchers/`](../src/fetchers/). The `SOURCES` setting chooses which are used (default: all six).

## How sources are used

- For each search, every enabled source that covers the chosen country is asked at the same time, once per job title.
- A source that errors, or takes longer than 25 seconds (`SOURCE_TIMEOUT_SECONDS`), is skipped. The search continues with the others.
- Each source's results for the same title, country and region are cached for 12 hours (`CACHE_TTL_SECONDS`), so repeated searches cost nothing.
- Results from all sources are merged: the same job listed on several sites becomes one result with every apply link. See [matching.md](matching.md).
- Each search writes one `Coverage:` line to the logs: jobs per source, jobs only that source found, and jobs with a real description. This shows which sources earn their place.

## The sources

| Source | Coverage | Key needed | Jobs per title |
|---|---|---|---|
| `serpapi` (Google Jobs) | About 100 countries | SerpApi key | Up to 50 |
| `adzuna` | 19 countries | Free key | Up to 50 |
| `thejobsapi` | US, Canada, UK, Australia, Germany | Free US sample or key | Up to 50 |
| `jobtech` | Sweden only | None | Up to 40 |
| `bundesagentur` | Germany only | None | Up to 25 |
| `jobicy` | Remote jobs, any country | None | Up to 15 |

### SerpApi (Google Jobs)

[SerpApi](https://serpapi.com/google-jobs-api) returns Google Jobs results, which gather ads from LinkedIn, Indeed, Glassdoor, company career pages and many other boards. It has the widest coverage, but every call is paid.

- **Cost**: every results page (10 jobs) is one paid call. Each job title fetches up to 5 pages (`NUM_SEARCH_PAGES`), so a 5-title search costs up to 25 calls. Paging stops early when Google has no more results.
- **Daily cap**: at most 100 calls per UTC day (`SERPAPI_DAILY_CALL_LIMIT`), so a bot or a busy day cannot use up the SerpApi allowance. Past the cap, searches continue with the other enabled sources. If none returns any jobs, the visitor is told that today's Google Jobs searches are used up and to try again tomorrow. The count is kept in Redis when it is configured; otherwise in the app's memory, where it resets when the app restarts.
- **Countries**: Google Jobs is not offered everywhere (for example Sweden, Poland, Australia and Ireland are missing). The list of supported countries is in the module, and the source is skipped elsewhere instead of paying for an error. The weekly sources check compares that list with SerpApi's published one and fails if it has changed.
- **Retries when Google finds nothing**: Google returns nothing for some searches that plainly have jobs, and which ones looks arbitrary: a country's name ("Switzerland", while "Zurich" works), a common title ("product manager" in Switzerland, while "product manager jobs" works). So an empty answer is retried, in order: the town or region, the country, its largest city (`LARGEST_CITY`), then the title with "jobs" added. Some searches find nothing whatever is tried ("product owner" in Switzerland, Germany and Austria, Dec 2026, even with Google asked in German); the other sources still cover them. The first try that finds jobs wins. Each extra try costs one call and happens only after an empty answer. The logs count how often a retry found jobs ("found jobs on try 2 of 3 (place)") and how often none did ("nothing after 3 tries"), never with the search text.
- **Dates**: Google gives relative dates ("3 days ago", "vor 3 Tagen"). They are converted to real dates, including in the major European languages.
- Disabled when `SERP_API_KEY` is empty.

### Adzuna

[Adzuna](https://developer.adzuna.com) covers 19 countries: Australia, Austria, Belgium, Brazil, Canada, France, Germany, India, Italy, Mexico, the Netherlands, New Zealand, Poland, Singapore, South Africa, Spain, Switzerland, the UK and the US. It fills gaps Google Jobs leaves, such as Australia, New Zealand and Poland.

- **Excerpts only**: Adzuna returns only the first ~500 characters of each ad. Matching works on that excerpt, which gives it less to go on than a full ad. When the same job also comes from another source, the merged result keeps the fuller description.
- **Attribution required**: Adzuna's terms require every Adzuna ad shown to carry an "Adzuna" label (at least 116 × 23 px) linking to the local Adzuna site. The module's `attribution(country)` provides the label and link, and each job card shows it. Keep this if you change the job card.
- **Key**: free, from developer.adzuna.com, set as `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`. Without them, Adzuna is skipped. The weekly sources check also skips Adzuna unless the key is added to the repository's GitHub secrets.

### The Jobs API

[The Jobs API](https://thejobsapi.com/docs/jobs) returns jobs from employer career sites, hiring systems and job boards in the United States, Canada, the United Kingdom, Australia and Germany, with ad text when available and the link to the original posting.

**Try with free sample jobs**. Set `THEJOBSAPI_MODE=sample` and search for a title in the US. Leave the region blank or use a US state name or postal abbreviation. The [shared sample](https://thejobsapi.com/docs#us-preview) contains 500 US jobs refreshed daily at midnight UTC. Sample searches use literal title matches, skip city searches, send no key and leave both daily budgets untouched.

**Connect your account**. Keep `THEJOBSAPI_MODE=account` and set `THEJOBSAPI_KEY` for full search in five countries. The free 14-day trial needs no card. Continued access requires a [subscription](https://thejobsapi.com/pricing).

- **Cost**: every request counts once and every job returned counts once. Each job title makes at most 3 requests (`MAX_REQUESTS`) and receives at most 50 jobs, so a 5-title search costs up to 15 requests and 250 jobs. A page never asks for more jobs than are still wanted. The API can return a short or empty page while more jobs follow, so paging stops only when it says there are no more, or after the 3 requests.
- **Daily caps**: at most 300 jobs (`THEJOBSAPI_DAILY_JOB_LIMIT`) and 150 requests (`THEJOBSAPI_DAILY_CALL_LIMIT`) per UTC day, which keeps a month inside the smallest plan (10,000 jobs and 5,000 requests). Past either cap, the source is skipped until the next day. Use Redis to share these counts across workers. Without Redis, each process has its own counters that reset on restart.
- **Regions**: the form's region is sent as the state, province or region by name and, if the API does not read it that way, once more as a town. The API's UK regions are the four nations, not counties, so a UK county is tried as a town only and usually finds nothing. What worked for a place is remembered for 12 hours, so a place the API does not know is not paid for again.
- **Errors**: a wrong key, an ended trial or a used-up allowance is logged with a link to the page that fixes it, never with the key or the search text ([error reference](https://thejobsapi.com/docs/errors)). "Too many requests" is retried once, after the wait the API asks for (5 seconds at most).
- **Terms**: [the terms](https://thejobsapi.com/terms) ask that each job shown keeps the link to the original posting; it is the job's first apply link. Caching and ranking are allowed. No credit label is required.
- **Key**: from [thejobsapi.com](https://thejobsapi.com/sign-up), set as `THEJOBSAPI_KEY` and sent only in the `Authorization` header. Without it, the source is skipped.

### JobTech (Sweden)

Arbetsförmedlingen's [JobTech JobSearch API](https://jobsearch.api.jobtechdev.se), the Swedish public employment service. Free, no key, full descriptions.

- **Sweden only.** It is not used for any other country.
- The town or region is added to the search text.
- Each job links to the employer's application page and to the ad on Platsbanken.

### Bundesagentur für Arbeit (Germany)

The German Federal Employment Agency's job search ([community documentation](https://github.com/bundesAPI/jobsuche-api)). Free, no key of our own.

- **Unofficial**: this is the API behind arbeitsagentur.de, used with the public key the website itself uses. It is not a supported product and could change or stop without notice. The weekly sources check exists largely to catch that.
- **Germany only.**
- The search returns no description, so the details of the top 25 results are fetched separately (8 at a time). If a detail request fails, the job is still kept without a description.

### Jobicy (remote jobs)

[Jobicy](https://jobi.cy/apidocs) lists remote jobs. Free, no key.

- Only jobs from the last 7 days.
- Jobicy's search is loose, so results are kept only if the job is open to the searched country (directly or through a region such as "Europe", "EMEA" or "LATAM") and its title fits the search.
- At most 15 jobs per title, so remote jobs complement local ones without crowding them out.
- Jobicy's terms ask that listings credit Jobicy and link to the Jobicy job page; the apply link points there.

## Checking the sources

`scripts/probe_sources.py` runs real searches and reports, per source, how many jobs it found, how many no other source had, and how many have a description, a date, an apply link and a title that fits the search.

```bash
uv run python scripts/probe_sources.py           # full matrix, free sources
uv run python scripts/probe_sources.py --paid    # also SerpApi (about 3 paid calls per query) and The Jobs API (up to 50 jobs per query)
uv run python scripts/probe_sources.py --quick   # one search per free source; exits with an error if one is broken
```

The `--quick` mode runs every Monday in GitHub Actions ([`sources-check.yml`](../.github/workflows/sources-check.yml)). If a source breaks, the run fails and GitHub emails the repository owner.

## Adding a source

1. **Create a module** in [`src/fetchers/`](../src/fetchers/), named after the source. It must define:

   | Name | What it is |
   |---|---|
   | `NAME` | Short identifier, the same as the module name. Used in `SOURCES` and in the logs. |
   | `supports(country)` | Returns `True` if the source has jobs for this country. `country` is a dict: `{"name": "Germany", "code": "de"}`. Return `False` when a required key is missing. |
   | `async search(session, term, country, region)` | Returns a list of jobs posted in the last 30 days for one job title. `session` is a shared `aiohttp` session; `region` is a town or region, possibly empty. |
   | `attribution(country)` *(optional)* | Returns `{"label": ..., "url": ...}` if the source's terms require a credit on each of its ads. The job card shows it. |

   Build each job with the `job()` helper from [`src/fetchers/__init__.py`](../src/fetchers/__init__.py), which gives every source the same shape: title, company, location, plain-text description, posted date (converted to ISO 8601, UTC) and a list of apply links. Use `http.get_json` from [`src/fetchers/http.py`](../src/fetchers/http.py) for requests: it sets the user agent and never puts API keys in error messages.

   Raise `QuotaExceeded` only when a paid daily budget is used up. Any other error is caught and logged, and the source is skipped for that search.

2. **Enable it**: add its name to the default `SOURCES` in [`config.py`](../config.py) and [`.env.example`](../.env.example), and add any key it needs to both.

3. **Test it offline**: save a trimmed real response in `tests/fixtures/` and add a test to `tests/test_sources.py` that runs the module against it.

4. **Watch it**: add a search to `MATRIX`, and to `QUICK` if it is free, in `scripts/probe_sources.py`, so the weekly check covers it.

5. **Check the terms**: read the source's terms of use for attribution, caching and display rules before enabling it on the live site, and note them in the module's docstring and on this page.
