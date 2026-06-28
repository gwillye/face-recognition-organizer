# face-recognition-organizer

**Organize a large photo library by *who appears* in each photo — 100% offline, on your own machine.**

This is a clean, reusable extraction of a pipeline I actually ran on a personal
photo hard drive: a messy archive of phone backups and exports, deduplicated and
sorted into people and dates without a single byte leaving the computer.

---

## Problem

A real photo library is a mess:

- The same shot is saved many times — exact copies, plus resized/recompressed
  re-exports from WhatsApp, galleries, and backups.
- Photos are scattered across folders with meaningless names (`IMG_20220315.jpg`,
  `1547287861909.jpg`), so you can't find "all the photos of my brother".
- You want it sorted **by person** and **by date**, but you do **not** want to
  upload thousands of family photos to a cloud face-recognition service.

The goal: take one input folder, and produce a browsable tree organized **by
who appears** and **by when** — entirely **offline and private**.

## Approach

Four stages, each a small module you can run or import independently:

| Stage | Module | What it does | Why |
|------|--------|--------------|-----|
| 1. Dedup | `dedup.py` | Exact **pixel** hash (sha256 of decoded RGB) drops identical copies; **perceptual hash** (phash) catches the *same photo at a different resolution* and keeps the highest-res copy. | Phone backups carry massive redundancy. Exact dedup is cheap and unambiguous; phash then catches the resize/recompress variants. Dropping duplicates *first* means the expensive face stage runs on far fewer images. |
| 2. Detect + embed | `detect_embed.py` | **InsightFace `buffalo_l`** (detection + recognition only) finds faces and emits one **L2-normalized 512-d embedding** per face, on **CPU**. | `buffalo_l` is a strong, fully local model. Embeddings live in cosine space, which is exactly what the clustering needs. The pass is **resumable in chunks**, so a crash (or a flaky USB drive) resumes instead of restarting. |
| 3. Cluster | `cluster.py` | Groups embeddings into people with **DBSCAN** (cosine) by default, or **agglomerative** if you know/cap the number of people. Optional ground-truth seeding from already-named folders. | You don't know how many distinct people exist, and many faces appear only once — DBSCAN needs no target count and labels sparse faces as noise. Cosine distance matches how the embeddings were trained. |
| 4. Organize | `organize.py` | Copies each kept photo into `Fotos/<year-month>/` (by time) **and** `Pessoas/<person>/` (by who appears). Dates come from EXIF → filename → mtime. | Two complementary views of the same photos. Everything is logged to a reversible manifest, and the **source folder is never modified** (copy, not move). |

`run.py` wires all four together behind a single `--input / --output` command.

### Why each choice, briefly

- **Content hashing, never filenames.** Two files named differently can be the
  same pixels; two files named identically can be different. Dedup is decided by
  pixels and perceptual hash only.
- **Classify/dedup before the face model.** Face detection + per-face
  recognition is the slow part. Cutting duplicates first roughly halves the work.
- **Ground-truth seeding is optional.** If you already named some folders
  (`Alice/`, `Bob/`), pass those labels: the pipeline builds each known person's
  centroid from their *dominant* sub-cluster (so a bystander who wandered into a
  few of Alice's photos doesn't pollute Alice), then attaches matching faces and
  clusters only the rest into `Person_01`, `Person_02`, …

## How to run on YOUR OWN folder

```bash
# 1. install (CPU-only; no GPU required)
python -m venv .venv && . .venv/Scripts/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. dry-run first (writes nothing; prints what it would do)
python -m face_organizer.run --input "D:/MyPhotos" --output "D:/Organized"

# 3. apply for real (copies into Fotos/ and Pessoas/, logs a manifest)
python -m face_organizer.run --input "D:/MyPhotos" --output "D:/Organized" --apply
```

Result:

```
D:/Organized/
  Fotos/2022/2022-03/15_IMG_20220315.jpg      # every photo, by time
  Pessoas/Person_01/15_IMG_20220315.jpg       # the same photo, by who appears
  Pessoas/Person_02/...
  Pessoas/_NoFace/...                          # photos with no detected face
  manifest.csv                                 # every copy, for reversal
```

Useful knobs:

- `--eps 0.40` — lower = stricter (splits more, fewer false merges);
  higher = looser (merges more). `0.45` is a sensible default.
- `--method agglomerative --people 30` — if you want to cap the number of people.
- `--no-dedup` — skip stage 1 if your library is already clean.

The **first** run downloads the `buffalo_l` weights into InsightFace's local
cache; every run after that is fully offline.

### Try it without real photos

A synthetic demo (colored geometric tiles — **not** faces, **not** people)
exercises the dedup and clustering logic end-to-end:

```bash
python demo/make_synthetic_demo.py     # generates demo/_synthetic/
python demo/run_demo.py                # runs the REAL dedup + clustering code
```

Expected output: 6 exact duplicates and 6 near-resolution duplicates detected,
48 distinct tiles kept, and 6 clusters recovered — `DEMO PASSED`.

## Results (real-world validation)

The original applied run, on a personal photo HD, processed roughly:

- **~2,800 images** → content dedup removed the redundant copies, then
- the face pass found **~8,886 faces**, which clustered into
- **~61 people** folders (a mix of ground-truth named folders and discovered
  `Person_NN` clusters), with the rest sorted chronologically into year/month.

That run was on **CPU only**, **offline**, and **reversible** via its manifest —
the same code paths shipped here. (No data from that run is included in this
repository; see Privacy.)

## Privacy

- **Everything runs locally.** No network calls, no cloud APIs, no uploads.
  After the one-time model-weights download, the pipeline works fully offline.
- **The source folder is never modified** — outputs are copies, and every copy
  is logged so the operation can be undone.
- **This repository ships CODE ONLY.** No photos, no face crops, no embeddings,
  and no identities are included. `.gitignore` blocks all image/`.npy`/manifest
  artifacts. The demo is purely synthetic geometric tiles.

## Limitations

- Clustering is unsupervised: the same person can split across two `Person_NN`
  clusters (different lighting/age/angle), or two people can occasionally merge.
  Tune `--eps` and rename/merge folders afterward.
- Faces too small, too blurry, or in heavy profile may be missed or land in
  `_Unknown`.
- Date extraction relies on EXIF → filename patterns → mtime; mtime can be wrong
  if files were copied around, so some photos may sort to the wrong month.
- Screenshots, memes, and stickers are treated like any other image; if they
  contain a face they'll be clustered too. (The original applied run had a
  separate photo-vs-non-photo classifier; that classification is out of scope
  for this generic extraction.)
- CPU runtime scales with the **number of faces**, not images — event photos
  with many faces dominate the time.

## Module map

```
face_organizer/
  dedup.py         # pixel + perceptual-hash dedup (pure planning, no I/O)
  detect_embed.py  # InsightFace buffalo_l detection + 512-d embeddings (resumable)
  cluster.py       # embeddings -> people (DBSCAN / agglomerative, cosine)
  organize.py      # folder into Fotos/<year-month>/ and Pessoas/<person>/
  run.py           # end-to-end CLI: --input --output [--apply]
demo/
  make_synthetic_demo.py  # generate synthetic tiles (no real faces)
  run_demo.py             # validate dedup + clustering offline
```
