# Changelog

All notable changes to Job Catcher are listed here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Anonymous visit notes in the server log, to learn what works and what doesn't: where visitors come from, how far they get, whether jobs are found and opened, and what fails. Searched job titles and keywords are noted only when several employers use them in the ads found. No cookies or IDs ([src/visits.py](src/visits.py)).
- The [Jobs API](https://thejobsapi.com) as an optional job source, in five countries by default and up to 59: ad text when available and a link to the original posting. It is a paid service with a free trial, off unless `THEJOBSAPI_KEY` is set, with daily caps on the jobs and requests it may use ([docs/sources.md](docs/sources.md#the-jobs-api)).
- Easier for search engines and AI assistants to understand and cite:
  - Structured data (schema.org) on the home page: what the app is and does, that it is free, its author, its source code and the FAQ, built from the same text as the page ([src/seo.py](src/seo.py), [src/faq.py](src/faq.py)).
  - [`/llms.txt`](static/llms.txt), a plain-text summary of the site for AI assistants and agents.
  - A 1200x630 sharing image, so links shared on LinkedIn, Slack and elsewhere show a large preview instead of the small logo ([scripts/social_card.py](scripts/social_card.py) redraws it).
- The FAQ is now a section of the page instead of a pop-up, so search engines weigh it fully; "Tips" in the form opens it at the search tips.
- Example searches under the job titles field ("Try Data Analyst, Nurse or Software Engineer"): one click shows real results before typing anything.
- A note under the country when few job sites cover it (e.g. Syria), saying to expect mostly remote jobs.
- When a search finds fewer than 10 jobs, one-click ways to widen it: past month, the whole country, more job titles.
- The last search (never the CV) is remembered on the visitor's own device and filled in on return, with a "Clear" link.

### Fixed

- The weekly sources check no longer reports Jobicy as broken when a quiet week has no matching job.
- Google Jobs results in Switzerland (and other countries whose name Google doesn't take as a place): when the country's name finds nothing, Google is asked again for the country's largest city (Zurich), which finds jobs around it.
- Google Jobs results for some common titles Google wrongly finds nothing for ("product manager" in Switzerland): an empty answer is now retried with "jobs" added to the title, after the usual places. The logs count which retry found jobs and how often none did, to spot other such gaps. Before, such searches showed only Adzuna and Jobicy jobs, with one apply link each.
- A source that refuses part of a search's simultaneous requests ("too many requests", seen with Adzuna on 5-title searches) is asked again after a short pause instead of losing those job titles.

### Changed

- Match tags renamed: Top match, Good match, Worth a look, Long shot (were High match, Mid match, Tiny maybe, Low match).
- Searches cover the past month by default (was the past week).
- More Google Jobs results: up to 5 pages (50 jobs) per job title instead of 3, as before 1.0.0, and a daily cap of 100 SerpApi calls instead of 50.
- Clearer, more accurate page text: the search form says which CV files are accepted and what keywords do; "How it works" names every source and says how the ranking was tuned (first with rankings by human experts, then on the test set); the FAQ explains each source's coverage and Google's daily limit, adds a tip to search in the local language, and the privacy section now mentions the per-visitor search limit, the hosting and the style files; error messages say what to do next.
- Adzuna jobs no longer have a separate "Jobs by Adzuna" button: their "Adzuna" apply link, which goes to Adzuna's site, now carries the credit Adzuna's terms require (the word "Adzuna", at least 116x23 px).
- Job descriptions show two lines at most until "Show more" opens the full ad.
- The "Why it matched:" label is gone from job cards to save space; the matched words still show as chips (screen readers still announce them as terms from your profile).
- A tidier results panel, still in place of the search form:
  - The panel is wider on large screens. A header shows the number of jobs and what was searched, with an "Edit search" button that keeps the form filled in. On phones the header stays at the top while scrolling, and the list scrolls with the page instead of inside a box.
  - While searching, the header says "Searching jobs…" with a Cancel button, and grey placeholder cards in the shape of job cards hold the space until the results arrive.
  - Job cards: the title links to the ad, the match tag is a coloured badge (its tooltip explains how tags are given), and one line shows company · city · how long ago it was posted ("3 days ago").
  - Jobs are grouped under High match, Mid match, Tiny maybe and Low match headings with counts.
  - At most three apply links show at first, with "+N more" for the rest.
  - The form counts job titles ("2 of 5"), and the keyword fields fold under "Refine with keywords (optional)"; that line goes away once they are opened.
- The page title, description and hero name what people search for ("free job search across sites, ranked by your CV"; Google Jobs, Adzuna; any language).
- One consistent look, from a single set of design values at the top of the stylesheet (colours, type sizes, corners, shadows, timing):
  - Purple throughout: buttons, links, icons, focus rings and the FAQ were partly Bootstrap's default blue.
  - 24 colours instead of 46, 5 type sizes instead of 22, 3 corner sizes instead of 12, 2 shadows instead of 10.
  - Buttons share one shape in three sizes; form fields are white with a plain border and a purple focus ring.
  - Bootstrap's own rules are no longer overridden for the whole site, and every forced-priority (`!important`) rule is gone.
  - Headings follow the page's structure (screen readers announce it correctly), with the same look.

## [1.1.0] - 2026-12-05

Better matches, about a third less memory, and less computing per search, so the site runs comfortably on Render's 512 MB plan.

### Added

- Optional error reports to Sentry (`SENTRY_DSN`): the error and where it happened, never CVs, form text, IP addresses or API keys. The privacy FAQ says so.
- The logs show each source's answer time, how a search's time splits between fetching and ranking, and, at startup, the server's CPU and its vector instructions.

### Changed

- **Better ranking at no extra cost**: on the test set, NDCG@10 0.57 → 0.60, good matches in the top 10 61% → 66%, "High match" judged good 55% → 59%.
  - Ads whose title contains a searched job title get a bonus.
  - The CV/ad similarity of German, Swedish and other non-English ads is lined up with the English ones. The English-only AI model used to score them lower across the board.
  - Eleven other embedding models, static embeddings and a reranker were measured, and none ranked better ([eval/README.md](eval/README.md)).
- **Much lower memory use**, with the same results:
  - pandas, scikit-learn, the langid language model and pdfplumber are gone. Job lists are plain Python lists, the word-overlap pre-selection and the CV's language are worked out directly, and PDF CVs are read with PDFium. Installed packages are ~310 MB smaller.
  - Memory freed after each search is handed back to the system, and large blocks stay out of the shared heap, so memory no longer ratchets up with every search.
  - On the live server, idle memory fell from ~300 to ~190 MB. On an x86 test server limited to 512 MB, four simultaneous 5-title searches with a PDF CV, which ran out of memory before, now peak at ~270 MB.
- **Less computing per search**:
  - Job ads seen again aren't run through the AI model again: a search re-run with other filters, another title or city that finds some of the same jobs, or another visitor. Their embeddings are kept in memory for the 2,000 most recent ads (~3.4 MB, `EMBEDDING_CACHE_SIZE`). A repeated search ranks ~15x faster. What remains is the CV, which is never kept.
  - The AI model reads one text piece at a time, so an ad's score no longer depends on the other ads in the search, which the cache needs.
  - Ad texts are tidied for display twice as fast.
- Searches without a CV may pick a few different jobs when there are more than 150, because the language of bare search words is now taken as English.

## [1.0.0] - 2026-12-05

The first stable release: Job Catcher now searches several job sources at once, ranks with a lighter and measurably better method, and has tests, CI and cost limits.

### Added

- **Several job sources in one search**, run in parallel: Google Jobs via SerpApi, Adzuna (19 countries, including Australia, New Zealand and Poland), Arbetsförmedlingen's JobTech (Sweden), the Bundesagentur für Arbeit (Germany) and Jobicy (remote jobs). A failing source is skipped instead of breaking the search, and each search logs how many jobs each source contributed.
- Duplicate ads from different sources are merged into one result that keeps the fullest description and every apply link.
- Adzuna ads show the "Adzuna" credit its terms require.
- **Cache and cost limits**: results are cached per source (in Redis when configured, otherwise in memory); SerpApi is capped at 50 paid calls a day, after which searches continue with the free sources; Google Jobs is skipped in countries where it isn't offered; paging stops when Google has no more results; a search with no results for a town is widened to the whole country; at most 5 job titles per search and 150 jobs ranked in full.
- **Ranking evaluation** (`eval/`): 14 anonymised CVs and 523 jobs judged 0-3, used to choose the ranking method. See [eval/README.md](eval/README.md).
- **"Why it matched"**: each job lists up to 5 words or phrases from the CV that also appear in the ad.
- **Ad excerpts** on each job card, with Show more / Show less.
- **Search progress**: a spinner and stage text while a search runs, a disabled search button, and a way to cancel.
- **Errors shown on the page** (announced to screen readers) instead of pop-ups.
- **SEO basics**: meta description, sharing tags (Open Graph and Twitter), canonical link and `/sitemap.xml`, all built from the new `SITE_URL` setting.
- The country field is pre-selected from the visitor's location when Cloudflare provides it.
- Google Jobs is searched in the local language, and posted dates are read in the major European languages.
- **Tests and CI**: an offline test suite (job sources are tested against recorded responses), a GitHub Actions workflow that runs lint, format check, a dependency-lock check and the tests on every push and pull request, a weekly check of the free job sources and of SerpApi's country list, and monthly grouped Dependabot updates.
- uv project setup with a lockfile, a gunicorn configuration and a `/healthz` health check kept out of the access log.
- `render.yaml` describing the Render setup; the AI model is downloaded at build time, and a push to `master` deploys once CI passes.
- Project documentation: a shorter README, [docs/matching.md](docs/matching.md), [docs/sources.md](docs/sources.md), CONTRIBUTING.md, SECURITY.md and this changelog.

### Changed

- **The AI model runs with ONNX Runtime instead of PyTorch**: the same scores with far less memory and a much smaller install.
- **New ranking**: score = search-word match plus half-weight CV/ad similarity, using the int8 version of all-MiniLM-L6-v2, with tiers set by rank within each search. On the evaluation set, NDCG@10 rose from 0.51 to 0.57, good matches in the top 10 from 50% to 61%, "High match" judged good from 13% to 55%, and ranking became about 3 times faster. See [docs/matching.md](docs/matching.md).
- The lowest tier is now called "Low match" (was "Irrelevant").
- Rankings run one at a time to keep memory use predictable.
- The code is split into small modules (`src/text.py`, `src/cv.py`, `src/forms.py`, `src/jobs.py`, `src/dates.py`, `src/errors.py`) with type hints, replacing `utils.py`; tests are split to match.
- Keywords and exclusions match whole words only: excluding "intern" no longer hides "international".
- CVs are embedded up to about 1,000 tokens instead of about 500, in batches that match the model's reference output.
- Apply links keep job ID parameters and drop only tracking ones; the job board blocklist matches domains instead of substrings.
- Rate limits use the visitor IP forwarded by Cloudflare.
- Page copy, "How it works" and the FAQ describe the current sources and matching method; the 2024 service notice is replaced by a coverage line.
- The mobile menu is readable (dark links and icon on the white panel) and closes after a link is tapped; the avatar no longer sits off-screen on narrow screens.

### Removed

- The JSearch fetcher and the JobSpy scraper.
- TF-IDF and "elite keyword" scores from the final ranking (they ranked barely better than chance). TF-IDF is still used to pre-select jobs when there are more than 150.
- Google Cloud Translate for reading posted dates, and the credentials it needed.
- The unused Procfile.

### Security

- Job ads and other text from the job sources are inserted into the page as plain text, never as HTML, closing cross-site scripting (XSS) holes.
- A strict Content Security Policy and other security headers on every response.
- CVs are processed in memory and never saved; previously they were written to an `uploads/` folder. Uploaded files are checked by their content, not their name.
- Error messages from job sources never include API keys.
- Per-visitor search limits now also apply per day (default 10 a minute and 60 a day), and the form fields have length limits.

[Unreleased]: https://github.com/Woolball/job-catcher/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/Woolball/job-catcher/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Woolball/job-catcher/releases/tag/v1.0.0
