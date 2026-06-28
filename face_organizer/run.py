#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run.py -- end-to-end driver: photo folder in, organized folders out.

Stages, in order:
    1. dedup        -- content-based dedup (pixel hash + perceptual hash)
    2. detect_embed -- InsightFace face detection + 512-d embeddings (resumable)
    3. cluster      -- group embeddings into people (DBSCAN / agglomerative)
    4. organize     -- copy into Fotos/<year-month>/ and Pessoas/<person>/

Everything is local and offline. The source folder is never modified: outputs
are COPIES under --output, logged to a reversible manifest. Dry-run by default;
add --apply to actually write the organized tree.

Example:
    python -m face_organizer.run --input "D:/MyPhotos" --output "D:/Organized" --apply
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from . import cluster as cluster_mod
from . import dedup as dedup_mod
from . import organize as organize_mod
from .detect_embed import detect_embed


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="face_organizer.run",
        description="Offline: organize a photo folder by who appears in each photo.",
    )
    ap.add_argument("--input", required=True, help="folder of photos to organize (read-only)")
    ap.add_argument("--output", required=True, help="where the organized tree is written")
    ap.add_argument("--work", default=None, help="scratch dir (default: <output>/_work)")
    ap.add_argument("--apply", action="store_true", help="write files (default: dry-run)")
    ap.add_argument("--method", default="dbscan", choices=["dbscan", "agglomerative"])
    ap.add_argument("--eps", type=float, default=cluster_mod.DBSCAN_EPS,
                    help="cosine-distance link threshold (lower = stricter)")
    ap.add_argument("--min-samples", type=int, default=cluster_mod.DBSCAN_MIN)
    ap.add_argument("--people", type=int, default=None,
                    help="target number of people (agglomerative only)")
    ap.add_argument("--no-dedup", action="store_true", help="skip the dedup stage")
    args = ap.parse_args(argv)

    work = args.work or os.path.join(args.output, "_work")
    os.makedirs(work, exist_ok=True)

    # ---- 1. dedup ----
    print("[1/4] dedup ...")
    records = dedup_mod.inventory(args.input)
    if args.no_dedup:
        keepers = [r.path for r in records]
        print("  dedup skipped: %d images" % len(keepers))
    else:
        plan = dedup_mod.plan(records)
        keepers = [r.path for r in plan.keepers]
        print("  %d images -> %d keepers (%d exact, %d near-res dups, %d review groups)"
              % (len(records), len(keepers), len(plan.exact_dups),
                 len(plan.nearres_dups), len(plan.review_groups)))

    # ---- 2. detect + embed ----
    print("[2/4] detect + embed faces (InsightFace buffalo_l, CPU) ...")
    emb, face_rows = detect_embed(keepers, work)

    # ---- 3. cluster ----
    print("[3/4] cluster embeddings into people ...")
    if len(emb) == 0:
        labels = []
        print("  no faces detected")
    else:
        labels = cluster_mod.cluster_embeddings(
            emb, method=args.method, eps=args.eps,
            min_samples=args.min_samples, n_people=args.people,
        )
        s = cluster_mod.summarize(labels)
        n_people = len([k for k in s if k != "_unassigned"])
        print("  %d faces -> %d people (%d unassigned)"
              % (len(labels), n_people, s["_unassigned"]))

    # ---- 4. organize ----
    print("[4/4] organize into Fotos/ + Pessoas/ ...")
    photo_people = organize_mod.photos_to_people(face_rows, labels, set(keepers))
    organize_mod.organize(photo_people, keepers, args.output, apply=args.apply)

    print("done. output: %s" % args.output)


if __name__ == "__main__":
    main()
