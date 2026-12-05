"""Which world regions a country belongs to, for remote jobs advertised as "Europe", "EMEA", "LATAM", etc."""

EUROPE = {"ad", "al", "at", "ba", "be", "bg", "by", "ch", "cy", "cz", "de", "dk", "ee", "es", "fi", "fo", "fr",
    "gb", "gi", "gr", "hr", "hu", "ie", "im", "is", "it", "li", "lt", "lu", "lv", "mc", "md", "me", "mk", "mt",
    "nl", "no", "pl", "pt", "ro", "rs", "ru", "se", "si", "sk", "sm", "ua", "va", "xk"}  # fmt: skip
MIDDLE_EAST = {"ae", "bh", "eg", "il", "iq", "ir", "jo", "kw", "lb", "om", "ps", "qa", "sa", "sy", "tr", "ye"}  # fmt: skip
AFRICA = {"ao", "bf", "bi", "bj", "bw", "cd", "cf", "cg", "ci", "cm", "cv", "dj", "dz", "er", "et", "ga", "gh",
    "gm", "gn", "gq", "gw", "ke", "km", "lr", "ls", "ly", "ma", "mg", "ml", "mr", "mu", "mw", "mz", "na", "ne",
    "ng", "rw", "sc", "sd", "sl", "sn", "so", "ss", "st", "sz", "td", "tg", "tn", "tz", "ug", "za", "zm", "zw"}  # fmt: skip
LATAM = {"ar", "bo", "br", "bz", "cl", "co", "cr", "cu", "do", "ec", "gt", "hn", "ht", "jm", "mx", "ni", "pa",
    "pe", "pr", "py", "sv", "tt", "uy", "ve"}  # fmt: skip
APAC = {"af", "au", "bd", "bn", "bt", "cn", "fj", "hk", "id", "in", "jp", "kh", "kr", "la", "lk", "mm", "mn", "mo",
    "mv", "my", "np", "nz", "pg", "ph", "pk", "sg", "th", "tl", "tw", "vn"}  # fmt: skip
NORTH_AMERICA = {"us", "ca"}

REGIONS = {
    "anywhere": None,  # None = every country
    "worldwide": None,
    "europe": EUROPE,
    "eu": EUROPE,
    "emea": EUROPE | MIDDLE_EAST | AFRICA,
    "middle east": MIDDLE_EAST,
    "africa": AFRICA,
    "latam": LATAM,
    "americas": LATAM | NORTH_AMERICA,
    "north america": NORTH_AMERICA,
    "apac": APAC,
    "asia": APAC,
}

# Short names some job boards use instead of the full country name
ALIASES = {"gb": {"uk", "united kingdom"}, "us": {"usa", "united states"}, "ae": {"uae"}, "cz": {"czechia"}}


def place_includes_country(place, country):
    """True if a comma-separated place list (e.g. 'EMEA, Canada') covers the country ({"name", "code"})."""
    code = country["code"].lower()
    names = {country["name"].lower(), *ALIASES.get(code, set())}
    for part in (p.strip().lower() for p in (place or "").split(",")):
        if part in names:
            return True
        if part in REGIONS and (REGIONS[part] is None or code in REGIONS[part]):
            return True
    return False
