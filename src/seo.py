"""Structured data (schema.org, JSON-LD) for the home page: tells search engines and AI assistants what Job Catcher
is, who made it and what the FAQ says, so they can describe and cite it correctly."""

import json

from .faq import FAQ

DESCRIPTION = (
    "Search Google Jobs, Adzuna and public job services in one go, in about 100 countries. "
    "Every result is ranked against your CV. Free, private, no sign-up."
)
REPOSITORY = "https://github.com/Woolball/job-catcher"
LICENCE = "https://www.gnu.org/licenses/agpl-3.0.html"


def structured_data(site_url):
    """The JSON-LD for the home page, safe to put inside a <script> element."""
    home = f"{site_url}/"
    author = {"@id": f"{home}#author"}
    graph = [
        {
            "@type": "WebSite",
            "@id": f"{home}#website",
            "url": home,
            "name": "Job Catcher",
            "description": DESCRIPTION,
            "inLanguage": "en",
            "publisher": author,
        },
        {
            "@type": "WebApplication",
            "@id": f"{home}#app",
            "name": "Job Catcher",
            "url": home,
            "description": DESCRIPTION,
            "image": f"{site_url}/static/social-card.png",
            "applicationCategory": "BusinessApplication",
            "applicationSubCategory": "Job search",
            "operatingSystem": "Any",
            "browserRequirements": "Requires JavaScript",
            "isAccessibleForFree": True,
            "offers": {"@type": "Offer", "price": "0", "priceCurrency": "EUR"},
            "featureList": [
                "Searches Google Jobs, Adzuna, the public job services of Sweden and Germany, and Jobicy at once",
                "Shows a job listed on several sites once, with every apply link",
                "Ranks every job against your CV with a language model and keyword matching",
                "Works in about 100 countries and in any language",
                "No accounts, cookies or trackers; the CV is never stored",
            ],
            "license": LICENCE,
            "isBasedOn": {"@id": f"{home}#source"},
            "author": author,
        },
        {
            "@type": "SoftwareSourceCode",
            "@id": f"{home}#source",
            "name": "Job Catcher source code",
            "codeRepository": REPOSITORY,
            "programmingLanguage": "Python",
            "license": LICENCE,
            "author": author,
        },
        {
            "@type": "Person",
            "@id": f"{home}#author",
            "name": "Ammar Halabi",
            "url": "https://www.linkedin.com/in/ammarhalabi/",
            "sameAs": ["https://www.linkedin.com/in/ammarhalabi/", "https://github.com/Woolball"],
        },
        {
            "@type": "FAQPage",
            "@id": f"{home}#faq",
            "mainEntity": [
                {
                    "@type": "Question",
                    "name": item["question"],
                    "acceptedAnswer": {"@type": "Answer", "text": " ".join(item["answer"].split())},
                }
                for item in FAQ
            ],
        },
    ]
    text = json.dumps({"@context": "https://schema.org", "@graph": graph}, ensure_ascii=False, indent=1)
    return text.replace("</", "<\\/")  # a "</script>" inside the data can't end the element early
