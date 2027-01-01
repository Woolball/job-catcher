"""The FAQ: shown on the home page and, word for word, in its structured data for search engines and AI assistants
(src/seo.py). Answers are trusted HTML written here, never user input."""

from config import Config

# Optional source, named only where it is switched on
JOBS_API = '<a href="https://thejobsapi.com/" target="_blank" rel="noopener noreferrer">The Jobs API</a>'
JOBS_API_ITEM = f"<li>{JOBS_API}, for some countries.</li>\n" if Config.THEJOBSAPI_KEY else ""
JOBS_API_PRIVACY = f"{JOBS_API} for some countries, " if Config.THEJOBSAPI_KEY else ""

FAQ = [
    {
        "id": "search-tips",
        "icon": "bi-search",
        "question": "How do I get the best results?",
        "answer": """<ul>
<li>Cast a wide net: list several titles, including variants and seniority levels <em>(e.g. Project Manager, Senior Project Manager, Program Manager)</em>. Weaker matches are ranked lower, so breadth costs you nothing.</li>
<li>Outside English-speaking markets, include titles in the local language <em>(e.g. Pflegefachkraft in Germany)</em>: many listings are published only in that language.</li>
<li>Upload your CV: it gives the ranking far more to work with than job titles alone.</li>
<li>Add preferred keywords that define your profile <em>(e.g. agile delivery, risk management, team leadership)</em>.</li>
</ul>""",
    },
    {
        "id": "sources",
        "icon": "bi-globe",
        "question": "Where do the results come from?",
        "answer": f"""<p>Job Catcher searches the sources that cover your country, all at once:</p>
<ul>
<li><strong>Google Jobs</strong>, which gathers ads from job boards such as LinkedIn, Indeed and Glassdoor and from company career pages, in about 100 countries. Google searches are subject to a daily quota; once it is reached, results come from the other sources.</li>
<li><strong>Adzuna</strong>, in 19 countries including the UK, the US, Australia and much of Europe.</li>
<li>The public job services of <strong>Sweden</strong> and <strong>Germany</strong>.</li>
{JOBS_API_ITEM}<li><strong>Jobicy</strong> for remote jobs.</li>
</ul>
<p>The same job listed on several sites is shown once, with a link to each site.</p>""",
    },
    {
        "id": "languages",
        "icon": "bi-translate",
        "question": "Is Job Catcher multilingual?",
        "answer": """<p>Yes. You can search and upload your CV in any language.</p>
<p>The language model is strongest in English, so scores are calibrated per language to keep listings in other languages from being penalised for their language alone. Keyword matching works identically in every language.</p>""",
    },
    {
        "id": "privacy",
        "icon": "bi-shield-lock",
        "question": "What happens to my CV and my data?",
        "answer": f"""<p>Your privacy is a priority. There are no accounts, cookies or trackers.</p>
<ul>
<li>Your CV is processed in memory to rank the results and discarded immediately. It is never stored.</li>
<li>Your search terms and location (never your CV) are sent to the job sources we search: <a href="https://serpapi.com/" target="_blank" rel="noopener noreferrer">SerpApi</a> (Google Jobs), the public job services of Sweden (<a href="https://jobtechdev.se/" target="_blank" rel="noopener noreferrer">Arbetsförmedlingen</a>) and Germany (<a href="https://www.arbeitsagentur.de/" target="_blank" rel="noopener noreferrer">Bundesagentur für Arbeit</a>) when you search there, <a href="https://www.adzuna.com/" target="_blank" rel="noopener noreferrer">Adzuna</a>, {JOBS_API_PRIVACY}and <a href="https://jobicy.com/" target="_blank" rel="noopener noreferrer">Jobicy</a> for remote jobs. Their results may be kept for up to 12 hours so repeated searches are faster.</li>
<li>Your IP address is used only to limit how many searches one visitor can run (10 a minute, 60 a day), and is kept no longer than a day.</li>
<li>Your last search (job titles, country and options, never your CV) is remembered in your browser, on your device only, so it is filled in when you come back. "Clear it", under the search button, forgets it.</li>
<li>To improve the site, we briefly keep anonymous notes on how it is used, including common job titles and keywords. Never who you are, and nothing from your CV.</li>
<li>Server logs keep only technical information (e.g. number of job titles, country, errors) for a short time. When something breaks, a technical error report (what failed and where in the code, never your CV, your search text or your IP address) is sent to <a href="https://sentry.io/" target="_blank" rel="noopener noreferrer">Sentry</a> so it can be fixed.</li>
<li>The site is hosted by <a href="https://render.com/" target="_blank" rel="noopener noreferrer">Render</a> in Frankfurt. Page styles are loaded from jsDelivr, and job board icons from DuckDuckGo.</li>
</ul>
<p>Job Catcher aggregates and ranks listings published elsewhere and cannot verify each one; some may be outdated or of low quality. Please confirm the details on the employer's or job board's site before applying.</p>""",
    },
]
