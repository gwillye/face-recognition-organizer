"""face_organizer — offline photo-library organizer by who appears in each photo.

Pipeline (all local, no network, no cloud):
    dedup        -> drop pixel-identical + lower-res near-duplicates (phash)
    detect_embed -> InsightFace buffalo_l face detection + 512-d embeddings
    cluster      -> group embeddings into people (DBSCAN / agglomerative, cosine)
    organize     -> folder into Pessoas/<person>/ and Fotos/<year-month>/

Run end-to-end with `python -m face_organizer.run --input IN --output OUT`.

Distilled from a real applied run on a personal photo HD
(~8,886 faces -> ~61 people). Ships code only: no photos, crops,
embeddings or identities are bundled.
"""

__version__ = "1.0.0"
