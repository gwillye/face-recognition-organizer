#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
detect_embed.py -- detect faces and compute embeddings, fully offline.

Uses InsightFace 'buffalo_l' with only the detection + recognition modules
enabled, producing one L2-normalized 512-d embedding per detected face. The
model runs on CPU by default (no GPU required) and downloads its weights once
to the local InsightFace cache; after that it is 100% offline.

Key robustness choices carried over from the original applied run:
  * Unicode-safe image decoding (cv2.imdecode on np.fromfile) so paths with
    accents/non-ASCII characters load correctly on Windows.
  * Resumable by chunks: results are flushed to disk every CHUNK images, so a
    crash (or a flaky USB drive) resumes instead of restarting the whole pass.
  * Records per-face detection score and bbox area fraction so downstream code
    can ignore tiny background faces and low-confidence detections.

Outputs (NumPy + CSV) feed cluster.py:
  embeddings.npy  -> (N, 512) float32, L2-normalized
  faces.csv       -> emb_idx;path;face_i;det_score;area_frac;imgW;imgH
"""
from __future__ import annotations

import csv
import glob
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EMB_DIM = 512
CHUNK = 200


@dataclass
class FaceRow:
    emb_idx: int
    path: str
    face_i: int
    det_score: float
    area_frac: float
    img_w: int
    img_h: int


def imread_unicode(path: str):
    """Decode an image via numpy buffer so non-ASCII paths work on Windows."""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _build_app(det_size: int = 640):
    # Imported lazily so `import face_organizer.dedup` does not require insightface.
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    return app


def _list_todo(images: list[str], chunk_dir: str) -> tuple[list[str], int]:
    """Return images not yet processed and the next chunk index (resume)."""
    done: set[str] = set()
    maxk = -1
    for p in glob.glob(os.path.join(chunk_dir, "faces_*.csv")):
        try:
            maxk = max(maxk, int(os.path.basename(p)[6:-4]))
        except ValueError:
            pass
        with open(p, "r", encoding="utf-8") as f:
            for row in csv.reader(f, delimiter=";"):
                if row and row[0] != "emb_idx":
                    done.add(row[1])
    todo = [p for p in images if p not in done]
    return todo, maxk + 1


def _write_chunk(chunk_dir: str, k: int, rows: list[FaceRow], embs: list[np.ndarray]):
    arr = np.array(embs, dtype="float32") if embs else np.zeros((0, EMB_DIM), "float32")
    np.save(os.path.join(chunk_dir, "emb_%05d.npy" % k), arr)
    with open(os.path.join(chunk_dir, "faces_%05d.csv" % k), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter=";")
        for r in rows:
            wr.writerow([r.emb_idx, r.path, r.face_i, r.det_score, r.area_frac, r.img_w, r.img_h])


def _merge(chunk_dir: str, out_emb: str, out_faces: str):
    embs_all: list[np.ndarray] = []
    rows_all: list[list] = []
    for ep in sorted(glob.glob(os.path.join(chunk_dir, "emb_*.npy"))):
        k = os.path.basename(ep)[4:-4]
        e = np.load(ep)
        base = len(embs_all)
        fp = os.path.join(chunk_dir, "faces_%s.csv" % k)
        with open(fp, "r", encoding="utf-8") as f:
            for row in csv.reader(f, delimiter=";"):
                row[0] = str(int(row[0]) + base)  # reindex emb_idx globally
                rows_all.append(row)
        embs_all.extend(list(e))
    arr = np.array(embs_all, dtype="float32") if embs_all else np.zeros((0, EMB_DIM), "float32")
    np.save(out_emb, arr)
    with open(out_faces, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["emb_idx", "path", "face_i", "det_score", "area_frac", "imgW", "imgH"])
        wr.writerows(rows_all)
    return len(embs_all), arr


def detect_embed(
    image_paths: list[str],
    work_dir: str,
    det_size: int = 640,
) -> tuple[np.ndarray, list[FaceRow]]:
    """Detect + embed faces for the given images, resumable via work_dir.

    Returns the merged (N, 512) embedding matrix and the per-face rows.
    """
    chunk_dir = os.path.join(work_dir, "face_chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    out_emb = os.path.join(work_dir, "embeddings.npy")
    out_faces = os.path.join(work_dir, "faces.csv")

    todo, k = _list_todo(image_paths, chunk_dir)
    if todo:
        app = _build_app(det_size)
        rows: list[FaceRow] = []
        embs: list[np.ndarray] = []
        n = 0
        t0 = time.time()
        for p in todo:
            n += 1
            img = imread_unicode(p)
            if img is not None:
                h, w = img.shape[:2]
                try:
                    faces = app.get(img)
                except Exception:
                    faces = []
                for fi, fc in enumerate(faces):
                    x1, y1, x2, y2 = fc.bbox
                    area = max(0.0, x2 - x1) * max(0.0, y2 - y1) / float(w * h)
                    rows.append(FaceRow(len(embs), p, fi, round(float(fc.det_score), 3),
                                        round(area, 4), w, h))
                    embs.append(fc.normed_embedding.astype("float32"))
            if n % CHUNK == 0:
                _write_chunk(chunk_dir, k, rows, embs)
                print("  chunk %d : %d imgs, %d faces (%.0fs)" % (k, n, len(embs), time.time() - t0),
                      flush=True)
                k += 1
                rows, embs = [], []
        if rows or embs or n:
            _write_chunk(chunk_dir, k, rows, embs)

    n_faces, arr = _merge(chunk_dir, out_emb, out_faces)
    # reload faces rows for the return value
    face_rows: list[FaceRow] = []
    with open(out_faces, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            face_rows.append(FaceRow(int(r["emb_idx"]), r["path"], int(r["face_i"]),
                                     float(r["det_score"]), float(r["area_frac"]),
                                     int(r["imgW"]), int(r["imgH"])))
    print("MERGE: %d faces -> %s" % (n_faces, out_emb))
    return arr, face_rows


if __name__ == "__main__":
    import argparse

    from .dedup import iter_images

    ap = argparse.ArgumentParser(description="Detect + embed faces (InsightFace buffalo_l, CPU).")
    ap.add_argument("root", help="folder of images")
    ap.add_argument("--work", default="./fo_work", help="working dir for chunks/outputs")
    args = ap.parse_args()
    detect_embed(list(iter_images(args.root)), args.work)
