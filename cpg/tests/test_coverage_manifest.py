"""C-1001 P3 C3, manifest half: a repository's optional `coverage` key (docs/plans/connected-code-graph-p3.md §3.3).

`coverage: {report, sidecar, format}` names two files inside the repository; `format` defaults to `coveragepy-json` and any other value is
refused with the code `coverage-format-unsupported` (lcov and Cobertura are P2's).
"""
from __future__ import annotations

import copy

import pytest
import yaml

from ccg import manifest as mf
from ccg.manifest import ManifestError
from test_manifest import good


def load(coverage):
    doc = good()
    if coverage is not None:
        doc["repos"][0]["coverage"] = coverage
    return mf.load_manifest_text(yaml.safe_dump(doc))


def test_a_repository_without_coverage_has_none():
    assert load(None).repos[0].coverage is None


def test_a_coverage_key_is_read_with_the_default_format():
    c = load({"report": ".cov/cov.json", "sidecar": ".cov/cov.sidecar.json"}).repos[0].coverage
    assert (c.report, c.sidecar, c.format) == (".cov/cov.json", ".cov/cov.sidecar.json", "coveragepy-json")


@pytest.mark.parametrize("fmt", ["lcov", "cobertura", "xml", "Coveragepy-json"])
def test_another_format_is_refused_with_the_unsupported_code(fmt):
    with pytest.raises(ManifestError) as e:
        load({"report": "c.json", "sidecar": "s.json", "format": fmt})
    assert e.value.codes == ("coverage-format-unsupported",)


@pytest.mark.parametrize("cov", [
    {"report": "c.json"}, {"sidecar": "s.json"}, {"report": "c.json", "sidecar": "s.json", "extra": 1},
    {"report": "/abs/c.json", "sidecar": "s.json"}, {"report": "../c.json", "sidecar": "s.json"}, {"report": "c.json", "sidecar": "a/../../s.json"},
    {"report": "", "sidecar": "s.json"}, "c.json",
])
def test_a_malformed_or_out_of_repository_coverage_key_is_refused(cov):
    with pytest.raises(ManifestError):
        load(cov)


def test_the_shipped_manifests_are_unchanged_by_the_new_key():
    assert all(r.coverage is None for r in mf.load_manifest(mf.__file__.replace("manifest.py", "system.yaml")).repos)
