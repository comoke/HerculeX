"""A sheet-wide cache of CT bricks for the screen: each brick is fetched once per sheet and every piece is served from it.

The screen builds one brick store per piece (pipeline.screen.store_for) and deletes it after the read. Neighbouring
pieces touch many of the same bricks, so without a cache a sheet downloads each brick again for every piece that touches
it: 4.5x the distinct bricks on PHerc0846B and 17.3x on PHerc0846A (12-02). The cache keeps the bricks it has fetched as
one file each under FOLDER, evicts the least recently used first when it would pass its cap, and never lets the disc go
under its floor: below that it evicts, and when nothing is left to evict it serves the piece without keeping the brick.
Bricks the scan never wrote (HTTP 403/404) are remembered as absent and never asked for again.

A piece's store is filled from the cache, so its bytes, and the maps read from it, are the same as a fetch's.

Shared safely (12-02 hardening; villa #2733's revision fix is the same class):
- Revision: the cache is bound to one published revision of the volume. Its bricks live under FOLDER/<revision>, where
  revision = sha256 of the level's URL and its `.zarray`'s ETag and Last-Modified. A re-published volume gets a new
  folder, so a store never mixes revisions. If the revision can't be read, the cache is bypassed for that volume.
- Several processes may fill one folder: each brick is written to a temporary file unique to its writer and renamed
  into place atomically, so a reader sees a whole brick or none. A brick another process has written counts as held,
  and a brick evicted under a reader's feet is fetched again.
"""

import hashlib
import json
import os
import shutil
import threading
import urllib.request
import uuid
from collections import OrderedDict
from pathlib import Path

GIB = 1 << 30


def revision_of(level_url, attempts=4):
    """{url, etag, last_modified, revision} of a zarr level from its .zarray's headers, or None when they can't be read."""
    import time

    for attempt in range(attempts):
        try:
            req = urllib.request.Request(level_url.rstrip("/") + "/.zarray", method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                etag, modified = r.headers.get("ETag"), r.headers.get("Last-Modified")
            if not etag and not modified:
                return None
            row = {"url": level_url, "etag": etag, "last_modified": modified}
            row["revision"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:16]
            return row
        except OSError:
            time.sleep(2**attempt)
    return None


class ChunkCache:
    def __init__(self, folder, cap_bytes, floor_bytes):
        self.root = Path(folder)
        self.folder = None  # bound to a volume revision by bind()
        self.bound = None
        self.cap, self.floor = int(cap_bytes), int(floor_bytes)
        self.lock = threading.Lock()
        self.kept = OrderedDict()  # key -> bytes on disc, least recently used first
        self.absent = set()
        self.used = 0
        self.stats = {"hits": 0, "misses": 0, "absent_hits": 0, "kept": 0, "evicted": 0, "not_kept": 0, "lost": 0}

    def bind(self, level_url, revision=None):
        """Use the folder of LEVEL_URL's current revision (REVISION: its revision_of row, for tests); False when the
        revision can't be read, and then the cache is bypassed."""
        if self.bound == level_url:
            return self.folder is not None
        row = revision if revision is not None else revision_of(level_url)
        with self.lock:
            self.bound, self.kept, self.absent, self.used = level_url, OrderedDict(), set(), 0
            if row is None:
                self.folder = None
                print(f"chunk cache: no revision for {level_url}; bypassed for this volume", flush=True)
                return False
            self.folder = self.root / row["revision"]
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "revision.json").write_text(json.dumps(row, indent=1))
            for f in sorted(self.folder.glob("*.raw"), key=lambda p: p.stat().st_mtime):
                self.kept[self._key(f.name)] = f.stat().st_size
            self.used = sum(self.kept.values())
        return True

    @staticmethod
    def _name(key):
        return "_".join(map(str, key)) + ".raw"

    @staticmethod
    def _key(name):
        return tuple(int(v) for v in name[: -len(".raw")].split("_"))

    def split(self, keys):
        """(keys held, keys absent in the scan, keys to fetch); held keys become the most recently used."""
        held, absent, wanted = [], [], []
        if self.folder is None:
            return held, absent, [tuple(k) for k in keys]
        with self.lock:
            for key in map(tuple, keys):
                if key not in self.kept and (f := self.folder / self._name(key)).is_file():
                    self.kept[key] = f.stat().st_size  # written by another process
                    self.used += self.kept[key]
                if key in self.kept:
                    self.kept.move_to_end(key)
                    held.append(key)
                elif key in self.absent:
                    absent.append(key)
                else:
                    wanted.append(key)
            self.stats["hits"] += len(held)
            self.stats["absent_hits"] += len(absent)
            self.stats["misses"] += len(wanted)
        return held, absent, wanted

    def read(self, key):
        """The brick's bytes, or None when it has gone (evicted by another process) and must be fetched again."""
        try:
            return (self.folder / self._name(key)).read_bytes()
        except FileNotFoundError:
            with self.lock:
                if self.kept.pop(key, None) is not None:
                    self.stats["lost"] += 1
            return None

    def put(self, key, body):
        """Keep a fetched brick (None: the scan has no such brick), evicting the oldest first for the cap and the floor."""
        key = tuple(key)
        if self.folder is None:
            return
        with self.lock:
            if body is None:
                self.absent.add(key)
                return
            if key in self.kept:
                return
            size = len(body)
            while self.kept and (self.used + size > self.cap or self._free() - size < self.floor):
                self._evict()
            if self.used + size > self.cap or self._free() - size < self.floor:
                self.stats["not_kept"] += 1
                return
            part = self.folder / f".{self._name(key)}.{os.getpid()}.{uuid.uuid4().hex}.part"
            part.write_bytes(body)
            os.replace(part, self.folder / self._name(key))
            self.kept[key] = size
            self.used += size
            self.stats["kept"] += 1

    def _free(self):
        return shutil.disk_usage(self.folder).free

    def _evict(self):
        key, size = self.kept.popitem(last=False)
        (self.folder / self._name(key)).unlink(missing_ok=True)
        self.used -= size
        self.stats["evicted"] += 1

    def summary(self):
        with self.lock:
            return {
                **self.stats,
                "bricks": len(self.kept),
                "gib": round(self.used / GIB, 2),
                "absent": len(self.absent),
            }
