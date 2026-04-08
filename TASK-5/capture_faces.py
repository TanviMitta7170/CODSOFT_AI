"""
capture_faces.py — Dataset Capture Mode
========================================
Captures face images from a webcam and saves them to the dataset/ folder.

Usage
-----
    python capture_faces.py --name "Alice" --count 50

Arguments
---------
  --name   : Identity label (person's name). Folder dataset/<name>/ is created.
  --count  : Number of face images to capture (default: 50).
  --camera : Camera index (default: 0 — first webcam).

Controls (live window)
----------------------
  SPACE / Enter  → Capture current frame
  Q              → Quit early
"""

import argparse
import cv2
import sys
from pathlib import Path

# Local utilities
from utils import (
    load_face_detector,
    detect_faces,
    crop_and_align_face,
    draw_face_box,
    DATASET_DIR,
    logger,
)


# ── Argument Parsing ──────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture face images for the Face Recognition dataset."
    )
    parser.add_argument("--name",   required=True,       help="Person's name (label)")
    parser.add_argument("--count",  type=int, default=50, help="Number of images to capture")
    parser.add_argument("--camera", type=int, default=0,  help="Webcam index (default 0)")
    return parser.parse_args()


# ── Main Capture Loop ─────────────────────────────────────────────────────────
def capture_faces(name: str, count: int, camera_idx: int) -> None:
    """
    Open the webcam, detect faces in real-time, and save the specified number
    of face crops to dataset/<name>/.

    Parameters
    ----------
    name       : Identity label for the person being captured.
    count      : How many face images to collect.
    camera_idx : OpenCV camera index (0 = default webcam).
    """
    # ── Setup ─────────────────────────────────────────────────────────────────
    person_dir = DATASET_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)

    # Count existing images so we don't overwrite
    existing = len(list(person_dir.glob("*.jpg")))
    logger.info(f"Saving to: {person_dir}  (existing: {existing})")

    detector = load_face_detector()

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        logger.error(f"Cannot open camera index {camera_idx}. "
                     "Try --camera 1 or check your webcam connection.")
        sys.exit(1)

    captured   = 0
    auto_mode  = False   # If True, captures every frame that has a face

    print("\n" + "="*55)
    print(f"  📸  Capturing {count} images for: {name}")
    print("="*55)
    print("  SPACE / Enter → capture current frame")
    print("  A             → toggle auto-capture mode")
    print("  Q             → quit early")
    print("="*55 + "\n")

    while captured < count:
        ret, frame = cap.read()
        if not ret:
            logger.error("Failed to read frame from camera.")
            break

        frame = cv2.flip(frame, 1)   # Mirror for natural feel
        display = frame.copy()

        faces = detect_faces(frame, detector)

        # Annotate all detected faces
        for (x, y, w, h) in faces:
            color = (0, 220, 0) if len(faces) == 1 else (0, 165, 255)
            draw_face_box(display, x, y, w, h, color=color)

        # HUD overlay
        cv2.putText(display,
                    f"Captured: {captured}/{count}  |  "
                    f"Faces: {len(faces)}  |  "
                    f"Auto: {'ON' if auto_mode else 'OFF'}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(f"Capture — {name}", display)
        key = cv2.waitKey(1) & 0xFF

        # ── Key handling ───────────────────────────────────────────────────
        if key in (ord(' '), 13):          # SPACE or Enter → manual capture
            should_save = True
        elif key == ord('a'):              # A → toggle auto mode
            auto_mode = not auto_mode
            logger.info(f"Auto-capture {'enabled' if auto_mode else 'disabled'}.")
            should_save = False
        elif key == ord('q'):              # Q → quit
            logger.info("Capture quit by user.")
            break
        else:
            should_save = auto_mode        # Auto mode saves every frame with a face

        # ── Save face crops ────────────────────────────────────────────────
        if should_save and len(faces) == 1:
            x, y, w, h = faces[0]
            face_crop = crop_and_align_face(frame, x, y, w, h)

            img_index = existing + captured
            save_path = person_dir / f"{name}_{img_index:04d}.jpg"
            cv2.imwrite(str(save_path), face_crop)
            captured += 1
            logger.info(f"  [{captured:>3}/{count}] Saved → {save_path.name}")

        elif should_save and len(faces) != 1:
            status = "No face detected." if len(faces) == 0 else f"{len(faces)} faces detected — need exactly 1."
            logger.warning(status)

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()

    print(f"\n✅  Done! {captured} images saved to: {person_dir}\n")


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    capture_faces(
        name=args.name,
        count=args.count,
        camera_idx=args.camera,
    )
