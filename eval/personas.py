"""The evaluation's job seekers: a real, anonymised CV each, and the search its owner would run.

CVs come from the public LiveCareer resume collection (https://huggingface.co/datasets/opensporks/resumes),
fetched by ID; they are kept in eval/data/ (git-ignored), never committed.
`where` picks the free sources that cover that market, so the job lists can be rebuilt without API keys.
"""

PERSONAS = [
    # Germany: Bundesagentur (German-language ads) + Arbeitnow (English and German)
    {"key": "web-developer", "cv_id": 12763627, "terms": ["web developer", ".NET developer", "Webentwickler"], "where": ("Germany", "de", "Berlin")},
    {"key": "hr-manager", "cv_id": 25824789, "terms": ["HR manager"], "where": ("Germany", "de", "München")},
    {"key": "head-chef", "cv_id": 27831220, "terms": ["chef", "sous chef", "Koch"], "where": ("Germany", "de", "Hamburg")},
    {"key": "aircraft-mechanic", "cv_id": 82738323, "terms": ["aircraft mechanic"], "where": ("Germany", "de", "")},
    {"key": "business-development", "cv_id": 65708020, "terms": ["business development manager"], "where": ("Germany", "de", "Berlin")},
    {"key": "finance-analyst", "cv_id": 23955183, "terms": ["financial analyst", "Finanzanalyst", "Controller"], "where": ("Germany", "de", "Frankfurt am Main")},
    # Sweden: JobTech (Swedish and English ads)
    {"key": "accountant", "cv_id": 15906625, "terms": ["accountant", "redovisningsekonom"], "where": ("Sweden", "se", "Stockholm")},
    {"key": "teacher", "cv_id": 22408666, "terms": ["teacher", "primary school teacher"], "where": ("Sweden", "se", "Stockholm")},
    {"key": "sysadmin", "cv_id": 26291616, "terms": ["system administrator", "IT infrastructure"], "where": ("Sweden", "se", "")},
    {"key": "nurse", "cv_id": 25834360, "terms": ["nurse"], "where": ("Sweden", "se", "")},
    # Remote: Jobicy, Himalayas, Remotive (English)
    {"key": "engineering-manager", "cv_id": 44624796, "terms": ["engineering manager"], "where": ("United States", "us", "")},
    {"key": "product-designer", "cv_id": 37058472, "terms": ["product designer"], "where": ("United States", "us", "")},
    {"key": "account-manager", "cv_id": 87118391, "terms": ["account manager", "sales"], "where": ("United States", "us", "")},
    {"key": "digital-marketing", "cv_id": 28609364, "terms": ["digital marketing"], "where": ("United States", "us", "")},
]  # fmt: skip
