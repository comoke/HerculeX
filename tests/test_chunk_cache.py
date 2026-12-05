"""The sheet-wide CT brick cache (storage.chunk_cache, 12-02): each brick is fetched once per sheet, a piece's store
holds the same bytes as with every brick fetched, the least recently used brick goes first, and the disc floor holds."""

import numpy as np
import pytest

from pipeline import screen
from storage import chunk_cache
from storage.brick_store import BrickStore
from storage.chunk_cache import ChunkCache

REV = {"url": "http://x/0", "etag": '"e1"', "last_modified": "d1", "revision": "rev1"}


def bound(folder, cap_bytes, floor_bytes, revision=REV):
    c = ChunkCache(folder, cap_bytes=cap_bytes, floor_bytes=floor_bytes)
    assert c.bind(revision["url"], revision)
    return c


BRICK = 8  # 8^3-byte bricks keep the test small


def body(key):
    return bytes(np.random.default_rng(hash(key) % 2**32).integers(0, 256, BRICK**3, dtype=np.uint8))


def test_cache_hits_absent_and_lru_eviction(tmp_path):
    c = bound(tmp_path / "c", 2 * BRICK**3, 0)
    c.put((0, 0, 0), body((0, 0, 0)))
    c.put((0, 0, 1), body((0, 0, 1)))
    c.put((0, 0, 2), None)  # the scan has no such brick
    held, absent, wanted = c.split([(0, 0, 0), (0, 0, 2), (0, 0, 3)])
    assert held == [(0, 0, 0)] and absent == [(0, 0, 2)] and wanted == [(0, 0, 3)]
    assert c.read((0, 0, 0)) == body((0, 0, 0))
    c.put((0, 0, 3), body((0, 0, 3)))  # over the cap: (0, 0, 1) is the least recently used and goes
    assert c.split([(0, 0, 1)])[2] == [(0, 0, 1)]
    assert c.split([(0, 0, 0), (0, 0, 3)])[0] == [(0, 0, 0), (0, 0, 3)]
    assert c.summary()["evicted"] == 1


def test_cache_never_takes_the_disc_under_its_floor(tmp_path, monkeypatch):
    c = bound(tmp_path / "c", 1 << 30, 10 * BRICK**3)
    free = {"bytes": 11 * BRICK**3}
    monkeypatch.setattr(c, "_free", lambda: free["bytes"] - c.used)
    c.put((0, 0, 0), body((0, 0, 0)))  # leaves exactly the floor
    c.put((0, 0, 1), body((0, 0, 1)))  # would go under it: the oldest is evicted to make room
    assert c.summary()["bricks"] == 1 and c.summary()["evicted"] == 1
    free["bytes"] = 5 * BRICK**3  # under the floor whatever is evicted: served, not kept
    c.put((0, 0, 2), body((0, 0, 2)))
    assert c.summary()["bricks"] == 0 and c.summary()["not_kept"] == 1


@pytest.fixture
def fake_scan(tmp_path, monkeypatch):
    """A 4x4x4-brick scan; a 'surface' is the set of bricks it touches; every GET is counted."""
    gets = []
    monkeypatch.setattr(chunk_cache, "revision_of", lambda url: REV)
    monkeypatch.setattr(
        screen.sampler,
        "scan_store",
        lambda scroll, scan, folder, level: (BrickStore(folder, (4 * BRICK,) * 3, (BRICK,) * 3), "http://x/0"),
    )

    def mark_ranges(ranges, store, margined, outward, stride):
        for k in margined:
            ranges[k] = (0, BRICK - 1)

    import sampling.touched_planes as tp

    monkeypatch.setattr(tp, "mark_ranges", mark_ranges)

    def fetched_all(url, items, deliver, **_):
        for key, _path in items:
            gets.append(key)
            deliver(key, None if key == (3, 3, 3) else body(key))
        return []

    monkeypatch.setattr(screen.sampler, "fetched_all", fetched_all)
    return gets


def bricks_of(store):
    return {
        tuple(i): (None if store.read_brick(tuple(i)) is None else store.read_brick(tuple(i)).tobytes())
        for i in np.argwhere(store.offsets != -1)
    }


def test_store_for_with_the_cache_holds_the_same_bytes_and_fetches_each_brick_once(tmp_path, fake_scan):
    a = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (3, 3, 3)]
    b = [(0, 0, 1), (0, 1, 0), (0, 1, 1), (3, 3, 3)]  # shares three bricks (one absent) with a
    plain = {}
    for name, keys in (("a", a), ("b", b)):
        store, _ = screen.store_for("S", "1", tmp_path / "plain" / name, (keys, None, {"stride": 1}))
        plain[name] = bricks_of(store)
    assert len(fake_scan) == 8
    fake_scan.clear()
    cache = ChunkCache(tmp_path / "chunks", cap_bytes=1 << 20, floor_bytes=0)
    for name, keys in (("a", a), ("b", b)):
        store, _ = screen.store_for("S", "1", tmp_path / "cached" / name, (keys, None, {"stride": 1}), cache)
        assert bricks_of(store) == plain[name]
    assert sorted(fake_scan) == sorted(set(a) | set(b))  # 5 distinct bricks, 5 GETs
    s = cache.summary()
    assert s["hits"] == 2 and s["absent_hits"] == 1 and s["misses"] == 5


def test_a_new_revision_gets_its_own_folder_and_an_unreadable_one_bypasses_the_cache(tmp_path, monkeypatch):
    a = bound(tmp_path / "c", 1 << 20, 0)
    a.put((0, 0, 0), body((0, 0, 0)))
    b = bound(tmp_path / "c", 1 << 20, 0, REV | {"etag": '"e2"', "revision": "rev2"})
    assert b.split([(0, 0, 0)])[2] == [(0, 0, 0)]  # never served from another revision
    monkeypatch.setattr(chunk_cache, "revision_of", lambda url: None)
    c = ChunkCache(tmp_path / "c", cap_bytes=1 << 20, floor_bytes=0)
    assert c.bind("http://y/0") is False
    c.put((0, 0, 0), body((0, 0, 0)))
    assert c.split([(0, 0, 0)])[2] == [(0, 0, 0)] and c.summary()["bricks"] == 0


def test_two_processes_share_one_folder_whole_bricks_only(tmp_path):
    one, two = bound(tmp_path / "c", 1 << 20, 0), bound(tmp_path / "c", 1 << 20, 0)
    one.put((0, 0, 1), body((0, 0, 1)))
    held, _, wanted = two.split([(0, 0, 1)])  # written by the other process: held, not fetched again
    assert held == [(0, 0, 1)] and not wanted and two.read((0, 0, 1)) == body((0, 0, 1))
    assert not list((tmp_path / "c").rglob("*.part"))  # temporary files are renamed into place
    one._evict()  # the other process evicts it under two's feet: two reads None and fetches it again
    assert two.read((0, 0, 1)) is None and two.summary()["lost"] == 1
