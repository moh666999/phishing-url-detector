"""Lexical feature extraction for URL phishing detection.

Every feature here is computed from the URL string alone. No network calls,
no WHOIS lookups, nothing that needs the page to load. That means the model
can score a URL the moment it appears in an email, a chat message or a log
file, before anyone clicks it.
"""

import math
import re
from urllib.parse import urlparse

# TLDs that dominate legitimate web traffic (used as a weak prior, not a rule)
COMMON_TLDS = {
    "com", "org", "net", "edu", "gov", "io", "co", "uk", "de", "fr", "ca",
    "au", "us", "nl", "se", "no", "fi", "dk", "it", "es", "jp", "kr", "in",
    "br", "mx", "za", "ch", "at", "be", "ie", "nz", "dev", "app", "ai",
}

# Words that show up constantly in phishing lures
SUSPICIOUS_KEYWORDS = {
    "login", "log-in", "signin", "sign-in", "verify", "verification",
    "secure", "security", "account", "update", "confirm", "confirmation",
    "banking", "bank", "password", "credential", "wallet", "invoice",
    "payment", "billing", "suspend", "suspended", "locked", "unlock",
    "alert", "urgent", "expire", "expired", "refund", "claim", "prize",
    "winner", "gift", "bonus", "free",
}

# Brands most often impersonated. A brand name anywhere outside the real
# domain is a classic red flag (e.g. paypal-secure.example.com).
BRAND_NAMES = {
    "paypal", "apple", "microsoft", "google", "amazon", "netflix",
    "facebook", "instagram", "whatsapp", "telegram", "coinbase", "binance",
    "chase", "wellsfargo", "citibank", "hsbc", "dhl", "fedex", "ups",
    "usps", "linkedin", "twitter", "dropbox", "adobe", "icloud", "outlook",
    "office365", "steam", "roblox", "discord",
}

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "buff.ly", "is.gd",
    "cutt.ly", "rebrand.ly", "shorturl.at", "rb.gy", "t.ly", "shorte.st",
    "adf.ly", "s.id", "tiny.cc",
}

IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "num_dots_hostname",
    "num_subdomains",
    "num_hyphens_hostname",
    "num_digits",
    "digit_ratio",
    "num_special_chars",
    "num_params",
    "url_entropy",
    "has_ip_host",
    "has_at_symbol",
    "has_double_slash_path",
    "uses_https",
    "https_token_in_path",
    "is_punycode",
    "has_nondefault_port",
    "tld_is_common",
    "tld_length",
    "num_suspicious_keywords",
    "brand_in_host_but_not_domain",
    "brand_in_path",
    "uses_url_shortener",
]


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _registrable_domain(hostname: str) -> str:
    """Cheap approximation of the registrable domain (last two labels).

    Good enough for a feature signal; it is not meant to replace a PSL parse.
    """
    parts = hostname.split(".")
    if len(parts) <= 2:
        return hostname
    # handle common two-level public suffixes like co.uk, com.au, com.br
    second_level = {"co", "com", "org", "net", "gov", "ac", "edu"}
    if len(parts) >= 3 and parts[-2] in second_level and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def extract_features(url: str) -> dict:
    """Turn one raw URL into the feature dict the model trains on."""
    url = url.strip()
    # urlparse needs a scheme to split things properly; phishing URLs in the
    # wild are often scheme-less, so add one just for parsing.
    parse_target = url if "://" in url else "http://" + url
    try:
        parsed = urlparse(parse_target)
    except ValueError:
        parsed = urlparse("http://invalid")

    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    registrable = _registrable_domain(hostname)

    labels = hostname.split(".") if hostname else []
    tld = labels[-1] if labels else ""
    subdomain_labels = labels[:-2] if len(labels) > 2 else []

    host_and_path = (hostname + path).lower()
    brand_in_host_not_domain = any(
        brand in hostname and brand not in registrable for brand in BRAND_NAMES
    )
    brand_in_path = any(brand in path.lower() for brand in BRAND_NAMES)

    digits = sum(ch.isdigit() for ch in url)
    special = sum(url.count(ch) for ch in "=?&%_@#+~!$'()*;,[]{}")
    keywords = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in host_and_path)

    try:
        port = parsed.port
    except ValueError:
        port = None

    return {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "num_dots_hostname": hostname.count("."),
        "num_subdomains": len(subdomain_labels),
        "num_hyphens_hostname": hostname.count("-"),
        "num_digits": digits,
        "digit_ratio": digits / max(len(url), 1),
        "num_special_chars": special,
        "num_params": query.count("&") + (1 if query else 0),
        "url_entropy": round(_shannon_entropy(url), 4),
        "has_ip_host": int(bool(IPV4_RE.match(hostname))),
        "has_at_symbol": int("@" in url),
        "has_double_slash_path": int("//" in path),
        "uses_https": int(parsed.scheme == "https"),
        "https_token_in_path": int("https" in path.lower()),
        "is_punycode": int("xn--" in hostname),
        "has_nondefault_port": int(port not in (None, 80, 443)),
        "tld_is_common": int(tld in COMMON_TLDS),
        "tld_length": len(tld),
        "num_suspicious_keywords": keywords,
        "brand_in_host_but_not_domain": int(brand_in_host_not_domain),
        "brand_in_path": int(brand_in_path),
        "uses_url_shortener": int(registrable in URL_SHORTENERS),
    }


def explain(url: str) -> list:
    """Human-readable list of the red flags that fired on one URL."""
    f = extract_features(url)
    reasons = []
    if f["has_ip_host"]:
        reasons.append("host is a raw IP address")
    if f["has_at_symbol"]:
        reasons.append("contains '@' (everything before it can be a decoy)")
    if f["brand_in_host_but_not_domain"]:
        reasons.append("a known brand name appears in the host but the real domain is something else")
    if f["brand_in_path"]:
        reasons.append("a known brand name appears in the path")
    if f["uses_url_shortener"]:
        reasons.append("uses a URL shortener, hiding the real destination")
    if f["is_punycode"]:
        reasons.append("punycode host (possible look-alike characters)")
    if f["has_nondefault_port"]:
        reasons.append("connects on a non-standard port")
    if f["has_double_slash_path"]:
        reasons.append("'//' inside the path (redirect trick)")
    if f["https_token_in_path"]:
        reasons.append("the word 'https' appears inside the path to look safe")
    if f["num_suspicious_keywords"]:
        reasons.append(f"{f['num_suspicious_keywords']} lure keyword(s) (login, verify, urgent, ...)")
    if f["num_subdomains"] >= 3:
        reasons.append(f"{f['num_subdomains']} subdomain levels")
    if f["url_length"] > 75:
        reasons.append(f"unusually long URL ({f['url_length']} chars)")
    if not f["uses_https"]:
        reasons.append("no HTTPS")
    if not f["tld_is_common"]:
        reasons.append("uncommon TLD")
    return reasons
