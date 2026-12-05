"""pipeline.brak reads brak's hx5 sheets by default (pinned), and his current hx6 sheets behind --surfaces-rev hx6."""

import json
import urllib.request

import pytest

from pipeline import brak

SCROLL, SCAN = "PHerc0846B", "20250804142305"


def test_default_is_hx5_at_its_pinned_revision():
    name, base, tree = brak.sheet_urls(SCROLL, SCAN)
    assert name == f"{SCROLL}-hx5-{SCAN}"
    assert brak.BRAK_REV == brak.HX5_REV == "06fe915fb2dc1e3826df665644ea3559f3bb5dfd"
    assert f"/resolve/{brak.BRAK_REV}/{SCROLL}/{name}/tifxyz" in base
    assert f"/tree/{brak.BRAK_REV}/{SCROLL}/{name}" in tree
    assert "/main/" not in base and "/main/" not in tree
    assert brak.resolve_rev(None) == brak.resolve_rev("hx5") == brak.BRAK_REV


def test_hx6_is_opt_in_behind_surfaces_rev():
    assert brak.resolve_rev("hx6") == brak.HX6_REV == "65a0167fb3b28b93e5fc6f8f8256dc90054410f1"
    for rev in ("hx6", brak.HX6_REV):
        name, base, tree = brak.sheet_urls(SCROLL, SCAN, rev)
        assert name == f"{SCROLL}-hx6-{SCAN}"
        assert f"/resolve/{brak.HX6_REV}/{SCROLL}/{name}/tifxyz" in base and f"/tree/{brak.HX6_REV}/" in tree


def test_cli_defaults_are_hx5(monkeypatch):
    seen = {}
    monkeypatch.setattr(brak, "run", lambda *a, rev=None: seen.setdefault("rev", rev))
    brak.main([SCROLL, "--scan", SCAN, "--run", "unused"])
    assert brak.resolve_rev(seen["rev"]) == brak.HX5_REV


def test_other_revisions_find_the_sheet_from_the_tree(monkeypatch):
    listing = [
        {"type": "directory", "path": f"{SCROLL}/{SCROLL}-hx6-{SCAN}"},
        {"type": "directory", "path": f"{SCROLL}/{SCROLL}-hx10-{SCAN}"},
        {"type": "directory", "path": f"{SCROLL}/{SCROLL}-hx9-99999999999999"},
        {"type": "file", "path": f"{SCROLL}/README.md"},
    ]

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(listing).encode()

    seen = []
    monkeypatch.setattr(brak.urllib.request, "urlopen", lambda url, timeout=0: seen.append(url) or Reply())
    name, base, _ = brak.sheet_urls(SCROLL, SCAN, "main")
    assert name == f"{SCROLL}-hx10-{SCAN}" and "/resolve/main/" in base and seen == [f"{brak.API}/tree/main/{SCROLL}"]


@pytest.mark.parametrize("rev", ["hx6", "hx5"])
def test_live_meta_at_the_pinned_revisions(rev):
    name, base, _ = brak.sheet_urls(SCROLL, SCAN, rev)
    try:
        with urllib.request.urlopen(f"{base}/meta.json", timeout=20) as f:
            meta = json.loads(f.read())
    except OSError as e:
        pytest.skip(f"offline: {e}")
    assert meta.get("format") == "tifxyz" and meta.get("name") == name
