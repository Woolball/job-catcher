# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

Use GitHub's private vulnerability reporting: go to the repository's [Security tab](https://github.com/Woolball/job-catcher/security) and choose **Report a vulnerability** (or open a [new security advisory](https://github.com/Woolball/job-catcher/security/advisories/new) directly). Include what you found, how to reproduce it, and what an attacker could do with it.

This is a one-person, unpaid project, so there is no bug bounty and no guaranteed response time, but every report will be read and you will get an answer.

## What data the site handles

- **CVs**: an uploaded CV (PDF, DOCX, RTF or TXT, up to 2 MB) is read in memory, its text is used for that one search, and it is then discarded. The app never saves it, puts it (or the AI model's summary of it) in a cache or logs its content, and it is not sent to any outside service: the AI model runs on the server itself. (One technical caveat: for uploads over 500 KB, the web framework buffers the request in an unnamed temporary file that the operating system deletes when the request ends.)
- **Search terms**: the job titles, country and region are sent to the job sources (see [docs/sources.md](docs/sources.md)). Each source's results are cached for up to 12 hours under a hashed key of the search. The AI model's summaries (embeddings) of recently seen job ads are kept in the app's memory to speed up later searches. The logs record how many titles were searched, the country, whether a region and a CV were given, and common job titles and keywords (see Usage notes).
- **IP addresses**: used only for rate limiting (how many searches a visitor may run), kept in Redis or memory for the length of the limit window.
- **Error reports**: when `SENTRY_DSN` is set, errors are reported to Sentry with the code path and the app's own log lines. Request bodies (the form and the CV), headers, cookies, IP addresses, variable values and the job sources' API keys are never included; a test (`tests/test_monitoring.py`) checks this.
- **Usage notes** ([src/visits.py](src/visits.py)), kept only in the server's own log, without a visitor ID or IP address:
  - What happened during a visit (e.g. came from Google, one search with a CV, two jobs opened, on a phone). The server accepts only a fixed list of words and small counts, so these cannot hold typed text.
  - The job titles and keywords searched, but only those that at least three employers use in the ads found. Anything else (a name, an email address) is counted, not written.
  - Nothing is stored on the device for this, and no notes are kept when the browser asks not to be tracked (Global Privacy Control or Do Not Track).
- **No accounts, cookies or trackers.** The visitor's browser loads job board icons from DuckDuckGo's icon service and some page libraries from the jsDelivr CDN.

The site sends a strict Content Security Policy and other security headers, inserts job ad text into the page as plain text (never as HTML), checks uploaded files by their content rather than their name, and limits searches per visitor.

## Supported versions

Only the current `master` branch, from which https://job-catcher.onrender.com is deployed, receives security fixes. Older versions and tags are not supported.
