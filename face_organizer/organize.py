#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
organize.py -- build the final, browsable folder tree from the pipeline outputs.

Produces two complementary views of the SAME photos:

  <output>/Fotos/<YEAR>/<YEAR-MM>/<DD>_<name>   -- every photo, by TIME (primary)
  <output>/Pessoas/<person>/<name>              -- the same photo, by WHO appears

The time tree is the canonical home (files are copied there once); the people
tree holds additional copies so you can browse "all photos of Person_03" without
losing the chronological organisation. Everything is logged to a manifest CSV so
the operation is fully reversible, and by default the source folder is left
untouched (copy, not move) -- safest for a first run.

Date resolution order (most reliable first):
  EXIF DateTimeOriginal  >  date parsed from filename  >  file mtime (fallback)

A photo with no detected face goes to Pessoas/_NoFace. A face that the clustering
step left unassigned contributes its photo to Pessoas/_Unknown.

This module is dry-run by default; pass apply=True (CLI: --apply) to write files.
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import time
from collections import defaultdict
from datetime import datetime

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

NO_FACE = "_NoFace"
UNKNOWN = "_Unknown"
_INVALID = re.compile(r'[<>:"/\\|?*]')


def safe_name(name: str) -> str:
    return _INVALID.sub("_", name).strip() or "_"


def _uniq(dest: str) -> str:
    base, ext = os.path.splitext(dest)
    n = 1
    while os.path.exists(dest):
        dest = "%s__%d%s" % (base, n, ext)
        n += 1
    return dest


# ---------------------------------------------------------------- date parsing
def _valid_ymd(y: int, m: int, d: int) -> bool:
    return 2000 <= y <= 2035 and 1 <= m <= 12 and 1 <= d <= 31


def date_from_exif(path: str) -> str:
    try:
        with Image.open(path) as img:
            ex = img.getexif()
            if not ex:
                return ""
            dto = ""
            try:
                sub = ex.get_ifd(0x8769)  # ExifIFD
                dto = str(sub.get(36867, "") or "")  # DateTimeOriginal
            except Exception:
                dto = ""
            dto = dto or str(ex.get(306, "") or "")  # DateTime fallback
    except Exception:
        return ""
    m = re.match(r"(\d{4})[:\-](\d{2})[:\-](\d{2})", dto.strip())
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid_ymd(y, mo, d):
            return "%04d-%02d-%02d" % (y, mo, d)
    return ""


def date_from_name(name: str) -> str:
    m = re.search(r"(20\d{2})[-_.](\d{2})[-_.](\d{2})", name)
    if m:
        y, mo, d = map(int, m.groups())
        if _valid_ymd(y, mo, d):
            return "%04d-%02d-%02d" % (y, mo, d)
    m = re.search(r"(20\d{2})(\d{2})(\d{2})", name)  # IMG_20220101 / -WA / DCIM
    if m:
        y, mo, d = map(int, m.groups())
        if _valid_ymd(y, mo, d):
            return "%04d-%02d-%02d" % (y, mo, d)
    m = re.search(r"(?<!\d)(1[0-9]{12})(?!\d)", name)  # 13-digit unix ms (gallery)
    if m:
        try:
            dt = datetime.fromtimestamp(int(m.group(1)) / 1000.0)
            if 2000 <= dt.year <= 2035:
                return dt.strftime("%Y-%m-%d")
        except Exception:
            pass
    return ""


def resolve_date(path: str) -> tuple[str, str]:
    d = date_from_exif(path)
    if d:
        return d, "exif"
    name = os.path.basename(path)
    d = date_from_name(name)
    if d:
        return d, "name"
    try:
        return datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d"), "mtime"
    except Exception:
        return "", "none"


# ----------------------------------------------------- photo -> people mapping
def photos_to_people(
    face_rows,
    labels: list[str | None],
    keeper_paths: set[str] | None = None,
    min_area: float = 0.015,
    det_min: float = 0.55,
) -> dict[str, set[str]]:
    """Map each photo path to the set of people present (relevant faces only).

    Tiny background faces and low-confidence detections are ignored when deciding
    who is "in" a photo, but still counted as presence for _Unknown.
    """
    photo_people: dict[str, set[str]] = defaultdict(set)
    for fr, lab in zip(face_rows, labels):
        if keeper_paths is not None and fr.path not in keeper_paths:
            continue
        if fr.area_frac >= min_area and fr.det_score >= det_min:
            photo_people[fr.path].add(lab if lab else UNKNOWN)
    return photo_people


# --------------------------------------------------------------------- mover
class _Mover:
    def __init__(self, manifest_path: str, apply: bool):
        self.apply = apply
        self.counts = {"foto": 0, "pessoa": 0, "error": 0}
        self.mf = None
        if apply:
            new = not os.path.exists(manifest_path)
            self.mf = open(manifest_path, "a", encoding="utf-8", newline="")
            if new:
                self.mf.write("timestamp;action;src;dest\n")

    def _log(self, action, src, dest):
        if self.mf:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            f = lambda s: str(s).replace(";", ",")
            self.mf.write(";".join([ts, action, f(src), f(dest)]) + "\n")

    def copy(self, src, dest, key):
        dest = _uniq(dest)
        if self.apply:
            try:
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copy2(src, dest)
                self._log("COPY", src, dest)
                self.counts[key] += 1
            except Exception as exc:
                self.counts["error"] += 1
                print("  ERROR copy %s: %s" % (src, str(exc)[:70]))
        else:
            self.counts[key] += 1
        return dest

    def close(self):
        if self.mf:
            self.mf.close()


def organize(
    photo_people: dict[str, set[str]],
    keeper_paths: list[str],
    output: str,
    apply: bool = False,
) -> dict[str, int]:
    """Folder keepers into Fotos/<year-month>/ and Pessoas/<person>/.

    Dry-run by default. Returns a counts dict.
    """
    fotos = os.path.join(output, "Fotos")
    pessoas = os.path.join(output, "Pessoas")
    manifest = os.path.join(output, "manifest.csv")
    mv = _Mover(manifest, apply)

    for src in keeper_paths:
        if not os.path.exists(src):
            continue
        name = os.path.basename(src)
        date, _ = resolve_date(src)
        if date and re.match(r"\d{4}-\d{2}-\d{2}", date):
            year, month, day = date[:4], date[:7], date[8:10]
            foto_dest = os.path.join(fotos, year, month, "%s_%s" % (day, name))
        else:
            foto_dest = os.path.join(fotos, "_NoDate", name)
        new_path = mv.copy(src, foto_dest, "foto")

        people = photo_people.get(src) or {NO_FACE}
        base = os.path.basename(new_path)
        for person in sorted(people):
            mv.copy(src, os.path.join(pessoas, safe_name(person), base), "pessoa")

    mv.close()
    print(("APPLIED" if apply else "DRY-RUN") + " -- summary:")
    for k, v in mv.counts.items():
        print("  %-8s %d" % (k, v))
    if not apply:
        print("Re-run with apply=True (CLI: --apply) to write files.")
    return mv.counts


if __name__ == "__main__":
    print("organize.py is driven by run.py; see `python -m face_organizer.run --help`.")
