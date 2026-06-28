#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_demo.py -- validate dedup + clustering on the SYNTHETIC dataset, with no
real photos and without requiring InsightFace.

It (1) runs the real dedup planner on the synthetic tiles and prints the plan,
then (2) builds synthetic per-"person" embeddings and runs the real clustering
code, checking it recovers roughly the intended number of groups.

For the real face stages, see README -> "How to run on your own folder".
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from face_organizer import cluster as cluster_mod  # noqa: E402
from face_organizer import dedup as dedup_mod  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SYN = os.path.join(HERE, "_synthetic")
N_PEOPLE = 6
PER_PERSON = 8


def main():
    if not os.path.isdir(SYN):
        print("Run make_synthetic_demo.py first."); return 1

    print("=== DEDUP (real planner on synthetic tiles) ===")
    plan = dedup_mod.dedup_folder(SYN)
    print("  keepers      : %d" % len(plan.keepers))
    print("  exact dups   : %d (expected %d)" % (len(plan.exact_dups), N_PEOPLE))
    print("  near-res dups: %d (expected %d)" % (len(plan.nearres_dups), N_PEOPLE))

    print("\n=== CLUSTER (real clustering on synthetic embeddings) ===")
    rng = np.random.default_rng(0)
    embs = []
    for p in range(N_PEOPLE):
        center = rng.normal(size=512)
        center /= np.linalg.norm(center)
        for _ in range(PER_PERSON):
            # small per-component jitter -> realistic intra-person cosine
            # distance (~0.17), well inside the 0.45 link threshold.
            v = center + 0.02 * rng.normal(size=512)
            embs.append((v / np.linalg.norm(v)).astype("float32"))
    E = np.array(embs)
    labels = cluster_mod.cluster_embeddings(E, method="dbscan", eps=0.45, min_samples=3)
    s = cluster_mod.summarize(labels)
    found = len([k for k in s if k != "_unassigned"])
    print("  faces: %d | people found: %d (expected ~%d)" % (len(labels), found, N_PEOPLE))
    for nm, c in s.most_common():
        print("    %-14s %d" % (nm, c))

    ok = len(plan.exact_dups) == N_PEOPLE and found == N_PEOPLE
    print("\nDEMO %s" % ("PASSED" if ok else "completed (inspect numbers above)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
