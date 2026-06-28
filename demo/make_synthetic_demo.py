#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_synthetic_demo.py -- generate a 100% SYNTHETIC dataset to exercise the
pipeline without any real photos, faces, or identities.

It creates plain colored geometric tiles (NOT faces): N synthetic "people", each
a distinct base color, with small per-image jitter so they form natural clusters
in embedding space. It also injects:
  * exact pixel duplicates (to trigger Tier-A dedup), and
  * resized copies of the same tile (to trigger Tier-B near-resolution dedup).

This lets you validate dedup + clustering + foldering logic offline. The face
DETECTION/EMBEDDING stage needs real face images, so this demo drives the
clustering directly on synthetic embeddings rather than through InsightFace.
See README "How to run on your own folder" for the real end-to-end path.

Nothing here is or contains a real person. Output goes to demo/_synthetic/.
"""
import os
import shutil

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "_synthetic")
N_PEOPLE = 6
PER_PERSON = 8
SIZE = 256


def base_color(i: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(1000 + i)
    return tuple(int(x) for x in rng.integers(40, 215, size=3))


def make_tile(color, jitter, seed) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    c = np.clip(np.array(color) + rng.integers(-jitter, jitter + 1, size=3), 0, 255)
    arr[:, :] = c
    # random rectangles so each distinct shot gets a distinct perceptual hash
    # (otherwise flat tiles all collapse into one near-dup group).
    for _ in range(5):
        x = int(rng.integers(0, SIZE - 60))
        y = int(rng.integers(0, SIZE - 60))
        w = int(rng.integers(30, 60))
        h = int(rng.integers(30, 60))
        shade = np.clip(c + rng.integers(-60, 60, size=3), 0, 255)
        arr[y:y + h, x:x + w] = shade
    return Image.fromarray(arr)


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)

    n_imgs = 0
    for p in range(N_PEOPLE):
        color = base_color(p)
        # image 0 is reused for the duplicate tests (same seed -> same pixels)
        img0 = make_tile(color, jitter=12, seed=p * 100)
        img0.save(os.path.join(OUT, "person%02d_00.png" % p))
        n_imgs += 1
        for k in range(1, PER_PERSON):
            make_tile(color, jitter=12, seed=p * 100 + k).save(
                os.path.join(OUT, "person%02d_%02d.png" % (p, k)))
            n_imgs += 1
        # one exact pixel duplicate of image 0 (Tier A)
        make_tile(color, jitter=12, seed=p * 100).save(
            os.path.join(OUT, "person%02d_EXACTDUP.png" % p))
        # one lower-resolution copy of image 0 (Tier B near-res)
        img0.resize((128, 128)).save(os.path.join(OUT, "person%02d_SMALL.png" % p))
        n_imgs += 2

    print("Synthetic dataset written to: %s" % OUT)
    print("  %d 'people' x %d tiles + per-person 1 exact dup + 1 resized = %d images"
          % (N_PEOPLE, PER_PERSON, n_imgs))


if __name__ == "__main__":
    main()
