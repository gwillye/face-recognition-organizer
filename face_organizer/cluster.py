#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
cluster.py -- turn face embeddings into PEOPLE.

Given L2-normalized 512-d embeddings, group faces that belong to the same
person. Two backends are offered; both work in cosine space because InsightFace
embeddings are designed for cosine similarity:

  * DBSCAN (default) -- density based, needs no target count, and labels sparse
    faces as noise (-1). Ideal for a real library where you do NOT know how many
    distinct people exist and many faces appear only once.
  * Agglomerative -- if you DO know (or want to cap) the number of people, set
    `n_people`; it merges with a cosine distance threshold instead.

Optional ground-truth seeding: if some faces already carry a known label (e.g.
they came from a folder you manually named), pass `known_labels`. For each known
person a centroid is built from their DOMINANT sub-cluster (so a bystander who
wanders into a few "Alice" photos does not pollute Alice's centroid), and every
other face within `sim_assign` cosine similarity is attached to that person.
Remaining faces are then clustered into Person_01, Person_02, ...

This is a pure-compute module: it returns labels, it does not touch the disk.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering

# Defaults distilled from the real applied run.
DBSCAN_EPS = 0.45      # cosine distance (1 - cos_sim) to link two faces
DBSCAN_MIN = 4         # min faces to form a new person
SIM_ASSIGN = 0.40      # min cosine similarity to attach a face to a known person
MIN_CLUSTER = 4        # discard clusters smaller than this


def _dominant_centroid(idxs: np.ndarray, emb: np.ndarray, eps: float = DBSCAN_EPS):
    """Centroid of the largest dense sub-cluster of a set of faces.

    Filters out bystanders/outliers before averaging, then re-normalizes.
    """
    if len(idxs) == 0:
        return None
    sub = emb[idxs]
    if len(idxs) <= 2:
        v = sub.mean(axis=0)
    else:
        labs = DBSCAN(eps=eps, min_samples=2, metric="cosine").fit(sub).labels_
        valid = [l for l in labs if l != -1]
        if not valid:
            v = sub.mean(axis=0)
        else:
            big = Counter(valid).most_common(1)[0][0]
            v = sub[labs == big].mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n else None


def cluster_embeddings(
    emb: np.ndarray,
    known_labels: list[str | None] | None = None,
    method: str = "dbscan",
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN,
    sim_assign: float = SIM_ASSIGN,
    min_cluster: int = MIN_CLUSTER,
    n_people: int | None = None,
    person_prefix: str = "Person_",
) -> list[str | None]:
    """Assign a person label to every face. Returns a list aligned with `emb`.

    A label of None means the face was too sparse/uncertain to assign.
    """
    n = len(emb)
    labels: list[str | None] = [None] * n
    if n == 0:
        return labels

    known_labels = known_labels or [None] * n

    # ---- 1. build centroids for known (ground-truth) people ----
    refs: dict[str, np.ndarray] = {}
    byperson: dict[str, list[int]] = {}
    for i, lab in enumerate(known_labels):
        if lab:
            byperson.setdefault(lab, []).append(i)
    for name, idxs in byperson.items():
        c = _dominant_centroid(np.array(idxs), emb, eps)
        if c is not None:
            refs[name] = c

    # ---- 2. attach each face to nearest known person within threshold ----
    unknown: list[int] = []
    if refs:
        ref_names = list(refs.keys())
        ref_mat = np.array([refs[nm] for nm in ref_names])
        for i in range(n):
            sims = ref_mat @ emb[i]
            j = int(np.argmax(sims))
            if sims[j] >= sim_assign:
                labels[i] = ref_names[j]
            else:
                unknown.append(i)
    else:
        unknown = list(range(n))

    if not unknown:
        return labels

    # ---- 3. cluster the remaining (unknown) faces ----
    U = emb[np.array(unknown)]
    if method == "agglomerative" and n_people is not None:
        algo = AgglomerativeClustering(n_clusters=n_people, metric="cosine", linkage="average")
        clab = algo.fit_predict(U)
    elif method == "agglomerative":
        # distance-threshold variant (no preset count); eps as cosine distance
        algo = AgglomerativeClustering(
            n_clusters=None, distance_threshold=eps, metric="cosine", linkage="average"
        )
        clab = algo.fit_predict(U)
    else:
        clab = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit(U).labels_

    sizes = Counter(l for l in clab if l != -1)
    keep = {l for l, c in sizes.items() if c >= min_cluster}
    rename: dict[int, str] = {}
    for nxt, l in enumerate(sorted(keep), start=1):
        rename[l] = "%s%02d" % (person_prefix, nxt)
    for pos, i in enumerate(unknown):
        labels[i] = rename.get(clab[pos])  # None if noise / too-small cluster

    return labels


def summarize(labels: list[str | None]) -> Counter:
    """Count faces per person label (None -> '_unassigned')."""
    return Counter(l if l else "_unassigned" for l in labels)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Cluster face embeddings into people.")
    ap.add_argument("embeddings", help="path to embeddings.npy (N,512 normalized)")
    ap.add_argument("--method", default="dbscan", choices=["dbscan", "agglomerative"])
    ap.add_argument("--eps", type=float, default=DBSCAN_EPS)
    ap.add_argument("--people", type=int, default=None, help="target count (agglomerative)")
    args = ap.parse_args()

    E = np.load(args.embeddings)
    labs = cluster_embeddings(E, method=args.method, eps=args.eps, n_people=args.people)
    s = summarize(labs)
    people = [k for k in s if k != "_unassigned"]
    print("faces: %d | people: %d | unassigned: %d" % (len(labs), len(people), s["_unassigned"]))
    for nm, c in s.most_common(30):
        print("  %-14s %d" % (nm, c))
