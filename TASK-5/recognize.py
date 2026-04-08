"""
recognize.py — Real-Time Face Recognition Mode
================================================
Opens the webcam, detects faces using Haar Cascade, generates embeddings on
the fly, and matches them against the stored database using cosine similarity.

Usage
-----
    python recognize.py
    python recognize.py --threshold 0.70 --method lbph --camera 0

Arguments
---------
  --threshold : Minimum cosine similarity to accept a match (default 0.75).
  --method    : Embedding method matching the one used during training.
  --camera    : Webcam index (default 0).

Controls (live window)
----------------------
  Q  → quit
  S  → save current frame as screenshot
  T  → increase threshold by 0.05
  Y  → decrease threshold by 0.05
"""

import argparse
import cv2
import sys
import time
from datetime import datetime
from pathlib import Path

from utils import (
    load_face_detector,
    detect_faces,
    crop_and_align_face,
    generate_embedding,
    load_embeddings,
    find_best_match,
    draw_face_box,
    logger,
    BASE_DIR,
)


# ── Argument Parsing ──────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time face recognition using stored embeddings."
    )
    parser.add_argument("--threshold", type=float, default=0.75,
                        help="Cosine similarity threshold for recognition (default 0.75)")
    parser.add_argument("--method",    default="lbph",
                        choices=["lbph", "deep"],
                        help="Embedding method (must match training, default lbph)")
    parser.add_argument("--camera",    type=int, default=0,
                        help="Webcam index (default 0)")
    return parser.parse_args()


# ── FPS Counter Helper ────────────────────────────────────────────────────────
class FPSCounter:
    """Simple rolling-window FPS tracker."""
    def __init__(self, window: int = 30):
        self._times  = []
        self._window = window

    def tick(self) -> float:
        now = time.time()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


# ── Recognition Loop ──────────────────────────────────────────────────────────
def recognize(threshold: float, method: str, camera_idx: int) -> None:
    """
    Main real-time recognition loop.

    Steps per frame
    ---------------
    1. Capture frame from webcam.
    2. Detect face bounding boxes with Haar Cascade.
    3. For each detected face:
         a. Crop & align the face ROI.
         b. Generate embedding vector.
         c. Compare embedding against stored database (cosine similarity).
         d. Display name + score if similarity ≥ threshold, else "Unknown".
    4. Overlay FPS and threshold HUD.

    Parameters
    ----------
    threshold  : Minimum cosine similarity for a positive match.
    method     : Embedding method (must match the training method used).
    camera_idx : OpenCV camera index.
    """
    # ── Load database ─────────────────────────────────────────────────────────
    database = load_embeddings()
    if not database:
        logger.error("Embedding database is empty. Run train_model.py first.")
        sys.exit(1)

    logger.info(f"Loaded {len(database)} identit(ies): {list(database.keys())}")

    detector   = load_face_detector()
    fps_counter = FPSCounter()

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        logger.error(f"Cannot open camera index {camera_idx}.")
        sys.exit(1)

    # Raise resolution if camera supports it
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    screenshots_dir = BASE_DIR / "screenshots"
    screenshots_dir.mkdir(exist_ok=True)

    print("\n" + "="*55)
    print("  🎯  Real-Time Face Recognition")
    print("="*55)
    print(f"  Method     : {method}")
    print(f"  Threshold  : {threshold:.2f}")
    print(f"  Identities : {list(database.keys())}")
    print("  Q → quit   S → screenshot   T/Y → ± threshold")
    print("="*55 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.error("Frame capture failed.")
            break

        frame = cv2.flip(frame, 1)   # Mirror
        display = frame.copy()

        # ── Detect ────────────────────────────────────────────────────────────
        faces = detect_faces(frame, detector)

        # ── Recognise each face ───────────────────────────────────────────────
        for (x, y, w, h) in faces:
            face_img = crop_and_align_face(frame, x, y, w, h)
            embedding = generate_embedding(face_img, method=method)

            if embedding is None:
                draw_face_box(display, x, y, w, h,
                              label="ERR", color=(0, 0, 200))
                continue

            name, score = find_best_match(embedding, database, threshold)

            # Colour coding: green = known, red = unknown
            color = (0, 230, 0) if name != "Unknown" else (0, 50, 220)
            draw_face_box(display, x, y, w, h,
                          label=name, score=score, color=color)

        # ── HUD ───────────────────────────────────────────────────────────────
        fps = fps_counter.tick()
        cv2.putText(display,
                    f"FPS: {fps:.1f}  |  Threshold: {threshold:.2f}  |  Faces: {len(faces)}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (200, 200, 200), 2, cv2.LINE_AA)

        cv2.imshow("Face Recognition AI", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            logger.info("Quit by user.")
            break

        elif key == ord('s'):
            ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
            out = screenshots_dir / f"capture_{ts}.jpg"
            cv2.imwrite(str(out), display)
            logger.info(f"Screenshot saved → {out}")

        elif key == ord('t'):
            threshold = min(1.0, round(threshold + 0.05, 2))
            logger.info(f"Threshold → {threshold:.2f}")

        elif key == ord('y'):
            threshold = max(0.0, round(threshold - 0.05, 2))
            logger.info(f"Threshold → {threshold:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    print("\n👋  Recognition session ended.\n")


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    recognize(
        threshold=args.threshold,
        method=args.method,
        camera_idx=args.camera,
    )
