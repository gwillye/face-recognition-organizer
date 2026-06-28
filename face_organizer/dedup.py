#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dedup.py -- find duplicate photos by CONTENT, never by filename.

Two tiers, mirroring the original applied pipeline:

  Tier A -- pixel-identical images (same exact RGB pixels). One is kept,
            the rest are flagged as exact duplicates.
  Tier B -- the SAME photo at different resolutions (same perceptual hash,
            different pixels, compatible aspect ratio). The highest-resolution
            copy is kept; the lower-res copies are flagged as near-duplicates.
            Groups whose aspect ratios diverge (a likely phash false positive)
            are flagged for review and never auto-dropped.

This module only PLANS. It returns a structure describing keepers and
duplicates; it does not move or delete anything. `organize.py` consumes the
list of keepers.

Why pixel-hash first, phash second:
  Phone backups carry enormous redundancy (same shot saved many times, plus
  resized/compressed re-exports). Exact pixel dedup is cheap and unambiguous;
  perceptual hashing then catches the resolution variants the exact hash misses.
"""
from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
import imagehash

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}
ASPECT_TOL = 1.03  # max/min aspect ratio allowed inside one near-dup group


@dataclass
class ImageRecord:
    path: str
    width: int = 0
    height: int = 0
    nbytes: int = 0
    phash: str = ""
    pixhash: str = ""
    error: str = ""

    @property
    def maxdim(self) -> int:
        return max(self.width, self.height)

    @property
    def aspect(self) -> float:
        if self.width == 0 or self.height == 0:
            return 0.0
        return max(self.width, self.height) / float(min(self.width, self.height))


@dataclass
class DedupResult:
    keepers: list[ImageRecord] = field(default_factory=list)
    exact_dups: list[tuple[ImageRecord, ImageRecord]] = field(default_factory=list)   # (dup, keeper)
    nearres_dups: list[tuple[ImageRecord, ImageRecord]] = field(default_factory=list)  # (dup, keeper)
    review_groups: list[list[ImageRecord]] = field(default_factory=list)

    @property
    def bytes_saved(self) -> int:
        return sum(d.nbytes for d, _ in self.exact_dups) + sum(d.nbytes for d, _ in self.nearres_dups)


def iter_images(root: str) -> Iterable[str]:
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                yield os.path.join(dp, fn)


def fingerprint(path: str) -> ImageRecord:
    """Compute exact-pixel hash + perceptual hash + dimensions for one image."""
    rec = ImageRecord(path=path)
    try:
        rec.nbytes = os.path.getsize(path)
    except OSError:
        pass
    try:
        with Image.open(path) as img:
            rec.width, rec.height = img.size
            rec.phash = str(imagehash.phash(img))
            rec.pixhash = hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()
    except Exception as exc:  # unreadable / truncated -> keep, but cannot dedup
        rec.error = str(exc)[:80]
    return rec


def inventory(root: str) -> list[ImageRecord]:
    return [fingerprint(p) for p in iter_images(root)]


def _exact_keeper_rank(r: ImageRecord):
    # prefer: has dimensions, larger file, shallower path, stable tiebreak
    return (0 if r.maxdim else 1, -r.nbytes, r.path.count(os.sep), r.path)


def _res_keeper_rank(r: ImageRecord):
    # prefer: higher resolution, larger file, shallower path
    return (-r.maxdim, -r.nbytes, r.path.count(os.sep), r.path)


def plan(records: list[ImageRecord]) -> DedupResult:
    """Build a dedup plan from image fingerprints. Pure function, no I/O."""
    res = DedupResult()
    usable = [r for r in records if r.pixhash]
    dropped: set[str] = set()

    # ---- Tier A: pixel-identical ----
    by_pix: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in usable:
        by_pix[r.pixhash].append(r)
    for grp in by_pix.values():
        if len(grp) < 2:
            continue
        g = sorted(grp, key=_exact_keeper_rank)
        keeper = g[0]
        for r in g[1:]:
            dropped.add(r.path)
            res.exact_dups.append((r, keeper))

    # ---- Tier B: same photo, different resolution ----
    by_phash: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in usable:
        if r.phash:
            by_phash[r.phash].append(r)
    for grp in by_phash.values():
        g = [r for r in grp if r.path not in dropped]
        if len(g) < 2:
            continue
        if len({r.pixhash for r in g}) < 2:  # all identical -> already Tier A
            continue
        asp = [r.aspect for r in g if r.aspect > 0]
        if asp and (max(asp) / min(asp) > ASPECT_TOL):
            res.review_groups.append(g)
            continue
        g = sorted(g, key=_res_keeper_rank)
        keeper = g[0]
        for r in g[1:]:
            dropped.add(r.path)
            res.nearres_dups.append((r, keeper))

    # ---- keepers = everything not dropped (unreadable images are kept) ----
    res.keepers = [r for r in records if r.path not in dropped]
    return res


def dedup_folder(root: str) -> DedupResult:
    """Convenience: inventory a folder and return the dedup plan."""
    return plan(inventory(root))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Plan content-based dedup of an image folder.")
    ap.add_argument("root", help="folder to scan (read-only; nothing is moved)")
    args = ap.parse_args()

    r = dedup_folder(args.root)
    print(f"images scanned : {len(r.keepers) + len(r.exact_dups) + len(r.nearres_dups)}")
    print(f"keepers        : {len(r.keepers)}")
    print(f"exact dups     : {len(r.exact_dups)}")
    print(f"near-res dups  : {len(r.nearres_dups)}")
    print(f"review groups  : {len(r.review_groups)}")
    print(f"space saveable : {r.bytes_saved / 1048576:.1f} MB")
