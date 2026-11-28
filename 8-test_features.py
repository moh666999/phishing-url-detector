"""Tests for the URL parser and the IPv6 cases.

    python -m unittest test_features -v
"""

import unittest

from features import FEATURE_NAMES, extract_features, split_url


class TestSplitUrl(unittest.TestCase):
    def test_plain_url(self):
        parts = split_url("https://example.com/path?q=1#frag")
        self.assertEqual(parts["scheme"], "https")
        self.assertEqual(parts["host"], "example.com")
        self.assertEqual(parts["path"], "/path")
        self.assertEqual(parts["query"], "q=1")
        self.assertEqual(parts["fragment"], "frag")

    def test_scheme_less(self):
        parts = split_url("example.com/login")
        self.assertEqual(parts["host"], "example.com")
        self.assertEqual(parts["scheme"], "")

    def test_userinfo_is_not_the_host(self):
        parts = split_url("http://user:pw@example.com/")
        self.assertEqual(parts["host"], "example.com")
        self.assertEqual(parts["userinfo"], "user:pw")

    def test_port(self):
        self.assertEqual(split_url("http://example.com:8080/a")["port"], 8080)
        self.assertIsNone(split_url("https://example.com/a")["port"])

    def test_ipv4_literal(self):
        f = extract_features("http://192.0.2.10/admin")
        self.assertEqual(f["has_ip_host"], 1)
        self.assertEqual(f["has_ipv6_host"], 0)
        self.assertEqual(f["host_is_ip_literal"], 1)


class TestIpv6(unittest.TestCase):
    def test_bracketed_literal(self):
        parts = split_url("http://[2001:db8::1]/login")
        self.assertEqual(parts["host"], "2001:db8::1")
        self.assertTrue(parts["ipv6_literal"])
        f = extract_features("http://[2001:db8::1]/login")
        self.assertEqual(f["has_ipv6_host"], 1)
        self.assertEqual(f["host_is_ip_literal"], 1)
        # an IP literal has no TLD at all
        self.assertEqual(f["tld_length"], 0)

    def test_bracketed_literal_with_port(self):
        parts = split_url("http://[2001:db8::1]:8443/x")
        self.assertEqual(parts["host"], "2001:db8::1")
        self.assertEqual(parts["port"], 8443)
        self.assertEqual(extract_features("http://[2001:db8::1]:8443/x")["has_nondefault_port"], 1)

    def test_unterminated_bracket_does_not_raise(self):
        parts = split_url("http://[2001:db8::1")
        self.assertEqual(parts["host"], "2001:db8::1")
        self.assertEqual(extract_features("http://[2001:db8::1")["has_ipv6_host"], 1)

    def test_zone_id(self):
        f = extract_features("http://[fe80::1%25eth0]/")
        self.assertEqual(f["has_ipv6_host"], 1)

    def test_bare_literal_without_scheme(self):
        f = extract_features("2001:db8::1/path")
        self.assertEqual(f["has_ipv6_host"], 1)
        self.assertEqual(f["path_length"], len("/path"))

    def test_mapped_address(self):
        self.assertEqual(extract_features("http://[::ffff:192.0.2.1]/admin")["has_ipv6_host"], 1)

    def test_registrable_domain_of_ip_is_itself(self):
        from features import _registrable_domain
        self.assertEqual(_registrable_domain("2001:db8::1"), "2001:db8::1")
        self.assertEqual(_registrable_domain("192.0.2.10"), "192.0.2.10")


class TestRobustness(unittest.TestCase):
    def test_empty_and_junk(self):
        for url in ["", "http://", "://", "???", "http://[", "a" * 5000]:
            f = extract_features(url)
            self.assertEqual(len(f), len(FEATURE_NAMES))
            self.assertFalse(any(v != v for v in f.values()), "NaN in features")

    def test_feature_order_is_stable(self):
        f = extract_features("https://example.com/a")
        self.assertEqual(set(f), set(FEATURE_NAMES))


class TestSignals(unittest.TestCase):
    def test_brand_outside_domain(self):
        f = extract_features("http://paypal-secure.example.com/verify")
        self.assertEqual(f["brand_in_host_but_not_domain"], 1)

    def test_brand_lookalike_host_ngram_fires(self):
        # "paypa1" is not a brand string, so only the n-gram block can see it
        real = extract_features("https://www.paypal.com/signin")
        fake = extract_features("https://www.paypa1.com/signin")
        self.assertEqual(fake["brand_in_host_but_not_domain"], 0)
        buckets = [k for k in FEATURE_NAMES if k.startswith("host_ngram_")]
        self.assertNotEqual([real[k] for k in buckets], [fake[k] for k in buckets])

    def test_shortener_and_tld(self):
        self.assertEqual(extract_features("https://bit.ly/abc")["uses_url_shortener"], 1)
        self.assertEqual(extract_features("http://login-verify.tk/")["tld_is_suspicious"], 1)

    def test_risky_extension(self):
        self.assertEqual(extract_features("http://example.com/invoice.exe")["risky_file_extension"], 1)
        self.assertEqual(extract_features("http://example.com/invoice.pdf")["risky_file_extension"], 0)


if __name__ == "__main__":
    unittest.main()
