"""
train_model.py — Training / Embedding Generation Mode
=======================================================
Reads all face images from dataset/, computes embeddings for each face,
and persists the embedding database to models/embeddings.pkl.

Usage
-----
    python train_model.py
    python train_model.py --method lbph
    python train_model.py --method deep      # requires: pip install face-recognition

Arguments
---------
  --method : Embedding method: "lbph" (default) or "deep" (dlib/FaceNet 128-d).

Pipeline
--------
  dataset/<name>/<images>
        ↓  detect face in each image
        ↓  crop & align face ROI
        ↓  generate embedding vector
        ↓  average embeddings per identity (optional)
  models/embeddings.pkl  ←  {name: [embedding, ...]}
"""

import argparse
import cv2
import sys
from pathlib import Path

from utils import (
    load_face_detector,
    detect_faces,
    crop_and_align_face,
    generate_embedding,
    save_embeddings,
    DATASET_DIR,
    logger,
)


# ── Argument Parsing ──────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate face embeddings from the captured dataset."
    )
    parser.add_argument(
        "--method",
        choices=["lbph", "deep"],
        default="lbph",
        help="Embedding method: 'lbph' (default) or 'deep' (face_recognition lib)",
    )
    return parser.parse_args()


# ── Training Loop ─────────────────────────────────────────────────────────────
def train(method: str) -> None:
    """
    Iterate over dataset/ sub-folders (one per identity), compute an embedding
    for every face image, and store the full database.

    Parameters
    ----------
    method : "lbph" or "deep" — passed to generate_embedding().
    """
    # ── Validate dataset ──────────────────────────────────────────────────────
    if not DATASET_DIR.exists() or not any(DATASET_DIR.iterdir()):
        logger.error(
            "dataset/ folder is empty or missing.\n"
            "Run  python capture_faces.py --name <YourName>  first."
        )
        sys.exit(1)

    identity_dirs = [d for d in DATASET_DIR.iterdir() if d.is_dir()]
    if not identity_dirs:
        logger.error("No identity sub-folders found in dataset/. Capture faces first.")
        sys.exit(1)

    logger.info(f"Training with method='{method}' on {len(identity_dirs)} identit(ies).")

    detector  = load_face_detector()
    database  = {}     # {name: [embedding, ...]}
    skipped   = 0
    processed = 0

    # ── Per-identity loop ─────────────────────────────────────────────────────
    for person_dir in sorted(identity_dirs):
        name  = person_dir.name
        imgs  = list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.png"))

        if not imgs:
            logger.warning(f"  [{name}] No images found — skipping.")
            continue

        logger.info(f"  [{name}] Processing {len(imgs)} images …")
        embeddings = []

        for img_path in imgs:
            frame = cv2.imread(str(img_path))
            if frame is None:
                logger.warning(f"    Could not read {img_path.name} — skipping.")
                skipped += 1
                continue

            # Try to detect a face; if the image is already a cropped face
            # (from capture_faces.py) detection should succeed easily.
            faces = detect_faces(frame, detector)

            if len(faces) == 0:
                # Treat the whole image as the face ROI (already cropped images)
                face_img = cv2.resize(frame, (128, 128), interpolation=cv2.INTER_AREA)
            else:
                x, y, w, h = faces[0]
                face_img = crop_and_align_face(frame, x, y, w, h)

            emb = generate_embedding(face_img, method=method)
            if emb is None:
                logger.warning(f"    Embedding failed for {img_path.name} — skipping.")
                skipped += 1
                continue

            embeddings.append(emb)
            processed += 1

        if embeddings:
            database[name] = embeddings
            logger.info(f"  [{name}] ✅  {len(embeddings)} embeddings generated.")
        else:
            logger.warning(f"  [{name}] ⚠️  No valid embeddings — identity excluded.")

    # ── Save ──────────────────────────────────────────────────────────────────
    if not database:
        logger.error("No embeddings were generated. Check your dataset images.")
        sys.exit(1)

    save_embeddings(database)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  🏋️  Training Complete")
    print("="*55)
    print(f"  Identities  : {len(database)}")
    print(f"  Processed   : {processed} images")
    print(f"  Skipped     : {skipped} images")
    for name, embs in database.items():
        print(f"    • {name:<20} {len(embs):>4} embeddings")
    print("="*55)
    print("  Run  python recognize.py  to start recognition.\n")


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    train(method=args.method)
