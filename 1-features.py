"""Lexical feature extraction for URL phishing detection.

Every feature here is computed from the URL string alone. No network calls,
no WHOIS lookups, nothing that needs the page to load. That means the model
can score a URL the moment it appears in an email, a chat message or a log
file, before anyone clicks it.

Hosts are parsed by hand instead of with urllib.parse. urllib raises
ValueError on a malformed IPv6 bracket and drops the port on some odd
authorities, and a detector that throws on hostile input is a detector an
attacker can silence. The parser below accepts everything and keeps going:

    http://example.com/path
    example.com/path?q=1                (no scheme)
    http://user:pw@example.com/         (userinfo)
    http://192.0.2.10/admin             (IPv4 literal)
    http://[2001:db8::1]/login          (IPv6 literal, RFC 3986 brackets)
    http://[2001:db8::1]:8443/x         (IPv6 literal with a port)
    http://[2001:db8::1               (unterminated bracket, still parsed)
    2001:db8::1/path                    (bare IPv6, no brackets, no scheme)
"""

import ipaddress
import math
import re
import zlib

# TLDs that dominate legitimate web traffic (used as a weak prior, not a rule)
COMMON_TLDS = {
    "com", "org", "net", "edu", "gov", "io", "co", "uk", "de", "fr", "ca",
    "au", "us", "nl", "se", "no", "fi", "dk", "it", "es", "jp", "kr", "in",
    "br", "mx", "za", "ch", "at", "be", "ie", "nz", "dev", "app", "ai",
}

# TLDs with a bad reputation: free registrations, high abuse rates, or
# names that impersonate file types. Not a rule, just a signal.
SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "zip", "mov", "top", "work", "click",
    "link", "live", "icu", "cam", "rest", "buzz", "sbs", "cfd", "monster",
    "quest", "cyou", "lol", "autos", "bond", "beauty", "makeup", "skin",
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

# Extensions that ship something executable or a container of executables
RISKY_EXTENSIONS = {
    "exe", "scr", "apk", "bat", "cmd", "msi", "jar", "vbs", "hta", "ps1",
    "docm", "xlsm", "pptm", "zip", "rar", "7z",
}

IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://")
DIGIT_RUN_RE = re.compile(r"\d+")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "fragment_length",
    "num_dots_hostname",
    "num_subdomains",
    "num_hyphens_hostname",
    "num_hyphens_total",
    "num_digits",
    "digit_ratio",
    "num_special_chars",
    "num_params",
    "url_entropy",
    "hostname_entropy",
    "path_entropy",
    "path_depth",
    "num_slashes",
    "num_equals",
    "num_percent",
    "num_uppercase",
    "has_ip_host",
    "has_ipv6_host",
    "host_is_ip_literal",
    "has_at_symbol",
    "has_double_slash_path",
    "uses_https",
    "https_token_in_path",
    "is_punycode",
    "has_nondefault_port",
    "tld_is_common",
    "tld_is_suspicious",
    "tld_length",
    "num_suspicious_keywords",
    "brand_in_host_but_not_domain",
    "brand_in_registrable_not_exact",
    "brand_in_path",
    "uses_url_shortener",
    "hostname_digit_ratio",
    "num_tokens_hostname",
    "num_digit_labels_hostname",
    "hyphen_in_registrable_domain",
    "host_has_underscore",
    "has_www",
    "longest_token_length",
    "longest_digit_run",
    "query_contains_url",
    "risky_file_extension",
]

# Character n-gram buckets for the hostname. Brand look-alikes ("paypa1.com",
# "micros0ft-login.co") are invisible to the hand-written features above but
# show up immediately in the character statistics of the host. Hashing keeps
# this a fixed-width, dependency-free block: the same URL always lands in the
# same buckets, so training and prediction agree.
HOST_NGRAM_BUCKETS = 96
HOST_NGRAM_SIZES = (3, 4)
FEATURE_NAMES += [f"host_ngram_{i:03d}" for i in range(HOST_NGRAM_BUCKETS)]


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_ipv4(host: str) -> bool:
    if not IPV4_RE.match(host):
        return False
    return all(int(part) <= 255 for part in host.split("."))


def _is_ipv6(host: str) -> bool:
    """True for an IPv6 literal, bracketed or bare, with or without a zone id."""
    if not host or ":" not in host:
        return False
    candidate = host.split("%", 1)[0]
    try:
        ipaddress.IPv6Address(candidate)
    except ValueError:
        return False
    return True


def split_url(raw: str) -> dict:
    """Split a URL into its parts without ever raising.

    Returns scheme, userinfo, host, port, path, query, fragment and a flag
    saying whether the host is an IPv6 literal.
    """
    url = (raw or "").strip()
    scheme = ""
    rest = url

    match = SCHEME_RE.match(url)
    if match:
        scheme = match.group(1).lower()
        rest = url[match.end():]
    elif url.startswith("//"):
        rest = url[2:]

    fragment = ""
    if "#" in rest:
        rest, fragment = rest.split("#", 1)

    cut = len(rest)
    for sep in ("/", "?"):
        idx = rest.find(sep)
        if idx != -1:
            cut = min(cut, idx)
    authority, tail = rest[:cut], rest[cut:]
    path, _, query = tail.partition("?")

    userinfo = ""
    if "@" in authority:
        userinfo, authority = authority.rsplit("@", 1)

    port = None
    host = authority
    ipv6_literal = False

    if authority.startswith("["):
        end = authority.find("]")
        if end != -1:
            host = authority[1:end]
            remainder = authority[end + 1:]
            if remainder.startswith(":") and remainder[1:].isdigit():
                port = int(remainder[1:])
            elif remainder.startswith(":"):
                port = -1
        else:
            # unterminated bracket - keep the rest as the host
            host = authority[1:]
        ipv6_literal = True
    elif authority.count(":") == 1:
        candidate_host, _, candidate_port = authority.partition(":")
        if candidate_port.isdigit():
            host, port = candidate_host, int(candidate_port)
        elif candidate_port:
            host, port = candidate_host, -1
        else:
            host = candidate_host
    elif authority.count(":") > 1:
        # bare IPv6 literal: the colons belong to the address, not a port
        host = authority
        ipv6_literal = True

    host = host.lower().rstrip(".")
    if not ipv6_literal:
        ipv6_literal = _is_ipv6(host)

    return {
        "scheme": scheme,
        "userinfo": userinfo,
        "host": host,
        "port": port,
        "path": path,
        "query": query,
        "fragment": fragment,
        "ipv6_literal": ipv6_literal,
    }


def _registrable_domain(hostname: str) -> str:
    """Cheap approximation of the registrable domain (last two labels).

    Good enough for a feature signal; it is not meant to replace a PSL parse.
    IP literals (v4 and v6) are returned unchanged - they have no registrable
    domain at all.
    """
    if not hostname or _is_ipv4(hostname) or _is_ipv6(hostname):
        return hostname
    parts = hostname.split(".")
    if len(parts) <= 2:
        return hostname
    # handle common two-level public suffixes like co.uk, com.au, com.br
    second_level = {"co", "com", "org", "net", "gov", "ac", "edu"}
    if len(parts) >= 3 and parts[-2] in second_level and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _host_ngram_features(hostname: str) -> list:
    """Counts of hashed character 3-grams and 4-grams of the hostname."""
    counts = [0.0] * HOST_NGRAM_BUCKETS
    if not hostname:
        return counts
    for size in HOST_NGRAM_SIZES:
        for i in range(len(hostname) - size + 1):
            gram = hostname[i:i + size]
            counts[zlib.crc32(gram.encode()) % HOST_NGRAM_BUCKETS] += 1.0
    return counts


def extract_features(url: str) -> dict:
    """Turn one raw URL into the feature dict the model trains on."""
    url = (url or "").strip()
    parts = split_url(url)
    hostname = parts["host"]
    path = parts["path"]
    query = parts["query"]
    fragment = parts["fragment"]
    is_v4 = _is_ipv4(hostname)
    is_v6 = parts["ipv6_literal"]
    registrable = _registrable_domain(hostname)

    if is_v4 or is_v6:
        labels = []
        tld = ""
    else:
        labels = [label for label in hostname.split(".") if label]
        tld = labels[-1] if labels else ""
    subdomain_labels = labels[:-2] if len(labels) > 2 else []

    host_and_path = (hostname + path).lower()
    brand_in_host_not_domain = any(
        brand in hostname and brand not in registrable for brand in BRAND_NAMES
    )
    first_label = registrable.split(".")[0] if registrable else ""
    brand_in_registrable_not_exact = any(
        brand in registrable and first_label != brand for brand in BRAND_NAMES
    )
    brand_in_path = any(brand in path.lower() for brand in BRAND_NAMES)

    digits = sum(ch.isdigit() for ch in url)
    special = sum(url.count(ch) for ch in "=?&%_@#+~!$'()*;,[]{}")
    keywords = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in host_and_path)
    uppercase = sum(ch.isupper() for ch in url)

    extension = ""
    last_segment = path.rsplit("/", 1)[-1]
    if "." in last_segment:
        extension = last_segment.rsplit(".", 1)[-1].lower()

    longest_digit_run = max((len(m) for m in DIGIT_RUN_RE.findall(url)), default=0)
    tokens = TOKEN_RE.findall(hostname)
    longest_token = max((len(t) for t in tokens), default=0)

    features = {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "fragment_length": len(fragment),
        "num_dots_hostname": hostname.count("."),
        "num_subdomains": len(subdomain_labels),
        "num_hyphens_hostname": hostname.count("-"),
        "num_hyphens_total": url.count("-"),
        "num_digits": digits,
        "digit_ratio": digits / max(len(url), 1),
        "num_special_chars": special,
        "num_params": query.count("&") + (1 if query else 0),
        "url_entropy": round(_shannon_entropy(url), 4),
        "hostname_entropy": round(_shannon_entropy(hostname), 4),
        "path_entropy": round(_shannon_entropy(path), 4),
        "path_depth": path.count("/"),
        "num_slashes": url.count("/"),
        "num_equals": url.count("="),
        "num_percent": url.count("%"),
        "num_uppercase": uppercase,
        "has_ip_host": int(is_v4),
        "has_ipv6_host": int(is_v6),
        "host_is_ip_literal": int(is_v4 or is_v6),
        "has_at_symbol": int("@" in url),
        "has_double_slash_path": int("//" in path),
        "uses_https": int(parts["scheme"] == "https"),
        "https_token_in_path": int("https" in path.lower()),
        "is_punycode": int("xn--" in hostname),
        "has_nondefault_port": int(parts["port"] not in (None, 80, 443)),
        "tld_is_common": int(tld in COMMON_TLDS),
        "tld_is_suspicious": int(tld in SUSPICIOUS_TLDS),
        "tld_length": len(tld),
        "num_suspicious_keywords": keywords,
        "brand_in_host_but_not_domain": int(brand_in_host_not_domain),
        "brand_in_registrable_not_exact": int(brand_in_registrable_not_exact),
        "brand_in_path": int(brand_in_path),
        "uses_url_shortener": int(registrable in URL_SHORTENERS),
        "hostname_digit_ratio": sum(ch.isdigit() for ch in hostname) / max(len(hostname), 1),
        "num_tokens_hostname": len(tokens),
        "num_digit_labels_hostname": sum(
            1 for label in labels if any(ch.isdigit() for ch in label)
        ),
        "hyphen_in_registrable_domain": int("-" in first_label),
        "host_has_underscore": int("_" in hostname),
        "has_www": int(hostname.startswith("www.")),
        "longest_token_length": longest_token,
        "longest_digit_run": longest_digit_run,
        "query_contains_url": int(
            "://" in query or "www." in query.lower() or "http" in query.lower()
        ),
        "risky_file_extension": int(extension in RISKY_EXTENSIONS),
    }

    for index, count in enumerate(_host_ngram_features(hostname)):
        features[f"host_ngram_{index:03d}"] = count
    return features


def explain(url: str) -> list:
    """Human-readable list of the red flags that fired on one URL."""
    f = extract_features(url)
    reasons = []
    if f["has_ipv6_host"]:
        reasons.append("host is a raw IPv6 address instead of a domain name")
    elif f["has_ip_host"]:
        reasons.append("host is a raw IP address")
    if f["has_at_symbol"]:
        reasons.append("contains '@' (everything before it can be a decoy)")
    if f["brand_in_registrable_not_exact"]:
        reasons.append("a brand name is inside the real domain but is not the brand's own domain")
    elif f["brand_in_host_but_not_domain"]:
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
    if f["risky_file_extension"]:
        reasons.append("links to a file type that can carry an executable")
    if not f["uses_https"]:
        reasons.append("no HTTPS")
    if f["tld_is_suspicious"]:
        reasons.append("TLD with a high abuse rate")
    elif not f["tld_is_common"]:
        reasons.append("uncommon TLD")
    return reasons
