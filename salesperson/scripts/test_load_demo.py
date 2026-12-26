"""Offline tests for load_demo.py — no server.

    python3 -m unittest salesperson/scripts/test_load_demo.py -v
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import load_demo  # noqa: E402

PRODUCT = {"productId": "p", "name": "P", "price": 1.0, "categoryLabel": "C", "tagline": "T"}
POLICIES = {"freeShippingFrom": 150, "shippingCharge": 15, "returnDays": 30, "warrantyYears": 2}


def run(idx: int, catalogue, status: int = 200):
    """One visitor without turns against a fake server: `(results, calls)`."""
    calls = []

    def http_json(method, url, token=None, body=None, timeout=30.0):
        calls.append((method, url, token))
        if url.endswith("/session"):
            return 200, {"participantId": "p-1", "token": "t", "displayName": body["displayName"],
                         "language": body["language"], "visit": "v"}, 1.0
        return status, catalogue, 1.0

    results = load_demo.Results()
    with mock.patch.object(load_demo, "http_json", http_json):
        load_demo.run_participant("http://shop", idx, 0, results, 1.0)
    return results, calls


class CatalogueReadTests(unittest.TestCase):
    def test_each_visitor_reads_the_catalogue_in_their_language_without_a_credential(self):
        for idx, language in enumerate(load_demo.LANGUAGES):
            results, calls = run(idx, {"products": [PRODUCT], "policies": POLICIES})
            self.assertEqual(
                calls[-1],
                ("GET", f"http://shop/shop/api/catalog?language={language}", None),
            )
            self.assertEqual(results.errors, [])
            self.assertEqual(len(results.samples["read"]), 1)

    def test_a_catalogue_the_page_could_not_show_is_an_error(self):
        for bad in (
            [PRODUCT],                                               # the form before U4
            None,
            {"products": [], "policies": POLICIES},
            {"products": [PRODUCT]},
            {"products": [{**PRODUCT, "tagline": None}], "policies": POLICIES},  # no text
        ):
            results, _calls = run(0, bad)
            self.assertEqual(len(results.errors), 1, bad)

    def test_a_refused_catalogue_read_is_an_error(self):
        results, _calls = run(0, {"error": "validation_failed"}, status=422)
        self.assertEqual(len(results.errors), 1)
        self.assertIn("422", results.errors[0])


if __name__ == "__main__":
    unittest.main()
