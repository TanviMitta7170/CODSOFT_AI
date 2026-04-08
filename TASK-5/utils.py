"""
utils.py — Shared utility functions for the Face Recognition AI System.

Provides:
  - Face detection via Haar Cascade
  - Face embedding generation (128-d via dlib / FaceNet stub)
  - Cosine similarity computation
  - Embedding persistence (save / load .pkl)
  - Logging helpers
"""

import os
import cv2
import numpy as np
import pickle
import logging
from pathlib import Path
from typing import Optional

# ── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("face_recognition_ai")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR  = BASE_DIR / "models"
EMBEDDINGS_FILE = MODELS_DIR / "embeddings.pkl"

DATASET_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# ── Haar Cascade ──────────────────────────────────────────────────────────────
def load_face_detector() -> cv2.CascadeClassifier:
    """
    Load OpenCV's pre-trained Haar Cascade face detector.

    Returns
    -------
    cv2.CascadeClassifier
        Loaded cascade classifier ready for detection.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar Cascade from: {cascade_path}")
    logger.info("Haar Cascade face detector loaded.")
    return detector


def detect_faces(frame: np.ndarray,
                 detector: cv2.CascadeClassifier,
                 scale_factor: float = 1.1,
                 min_neighbors: int = 5,
                 min_size: tuple = (60, 60)) -> list:
    """
    Detect faces in a BGR frame using Haar Cascade.

    Parameters
    ----------
    frame        : BGR image (H x W x 3 uint8)
    detector     : Loaded CascadeClassifier
    scale_factor : Image scale factor per pyramid level
    min_neighbors: Minimum neighbour rectangles to retain a detection
    min_size     : Minimum face bounding-box size in pixels

    Returns
    -------
    List of (x, y, w, h) tuples — one per detected face.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)          # improve contrast

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    return faces if len(faces) > 0 else []


# ── Face Alignment & Cropping ─────────────────────────────────────────────────
def crop_and_align_face(frame: np.ndarray,
                        x: int, y: int, w: int, h: int,
                        target_size: tuple = (128, 128)) -> np.ndarray:
    """
    Crop a detected face ROI and resize it to a fixed target size.

    Parameters
    ----------
    frame       : Full BGR frame
    x, y, w, h  : Bounding box from detect_faces()
    target_size : (width, height) to resize the cropped face to

    Returns
    -------
    Resized face BGR image.
    """
    # Add small padding around the box
    pad = int(0.10 * max(w, h))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(frame.shape[1], x + w + pad)
    y2 = min(frame.shape[0], y + h + pad)

    face_roi = frame[y1:y2, x1:x2]
    face_roi = cv2.resize(face_roi, target_size, interpolation=cv2.INTER_AREA)
    return face_roi


# ── Embedding Generation ──────────────────────────────────────────────────────
def generate_embedding(face_img: np.ndarray,
                       method: str = "lbph") -> Optional[np.ndarray]:
    """
    Generate a numerical face embedding (feature vector) from a face image.

    Two modes:
      "lbph"  — Local Binary Pattern Histogram (fast, no extra deps)
                 Produces a 256-d histogram vector.
      "deep"  — Placeholder for FaceNet / ArcFace integration.
                 Falls back to LBPH if face_recognition lib not installed.

    Parameters
    ----------
    face_img : Cropped, resized face image (BGR uint8)
    method   : "lbph" | "deep"

    Returns
    -------
    1-D numpy float32 array (the embedding), or None on failure.
    """
    if method == "deep":
        try:
            import face_recognition  # pip install face-recognition
            rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb)
            if encodings:
                return np.array(encodings[0], dtype=np.float32)
            logger.warning("No face encoding returned by face_recognition; falling back to LBPH.")
        except ImportError:
            logger.warning("face_recognition not installed; falling back to LBPH.")

    # ── LBPH-based embedding ─────────────────────────────────────────────────
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64))

    # Compute LBP histogram in 4 × 4 grid → 16 × 256 = 4096-d, then L2-normalise
    cell_h, cell_w = gray.shape[0] // 4, gray.shape[1] // 4
    histograms = []
    for row in range(4):
        for col in range(4):
            cell = gray[row * cell_h:(row + 1) * cell_h,
                        col * cell_w:(col + 1) * cell_w]
            lbp = _compute_lbp(cell)
            hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))
            histograms.append(hist.astype(np.float32))

    embedding = np.concatenate(histograms)
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding /= norm
    return embedding


def _compute_lbp(gray_cell: np.ndarray) -> np.ndarray:
    """Compute basic 8-neighbourhood LBP map for a single grayscale cell."""
    h, w = gray_cell.shape
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    neighbours = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    for i, (dr, dc) in enumerate(neighbours):
        shifted = gray_cell[1+dr:h-1+dr, 1+dc:w-1+dc] if dr != 0 or dc != 0 \
                  else gray_cell[1:h-1, 1:w-1]
        center  = gray_cell[1:h-1, 1:w-1]
        lbp += ((shifted >= center).astype(np.uint8)) << i
    return lbp


# ── Cosine Similarity ─────────────────────────────────────────────────────────
def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two embedding vectors.

    Cosine similarity = (A · B) / (|A| × |B|)

    Returns a value in [-1, 1]:
      1.0  → identical direction (same person)
      0.0  → orthogonal (unrelated)
     -1.0  → opposite direction

    Parameters
    ----------
    vec_a, vec_b : 1-D numpy arrays of the same length.

    Returns
    -------
    float — cosine similarity score.
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def find_best_match(query_embedding: np.ndarray,
                    database: dict,
                    threshold: float = 0.75) -> tuple:
    """
    Find the closest identity in the embedding database using cosine similarity.

    Parameters
    ----------
    query_embedding : 1-D float32 embedding of the unknown face.
    database        : {name: [embedding1, embedding2, ...]} from load_embeddings().
    threshold       : Minimum similarity score to accept a match.

    Returns
    -------
    (name, score) : Best matching name and similarity score.
                    Returns ("Unknown", best_score) if no match exceeds threshold.
    """
    best_name  = "Unknown"
    best_score = -1.0

    for name, embeddings in database.items():
        for emb in embeddings:
            score = cosine_similarity(query_embedding, emb)
            if score > best_score:
                best_score = score
                if score >= threshold:
                    best_name = name

    return best_name, round(best_score, 4)


# ── Embedding Persistence ─────────────────────────────────────────────────────
def save_embeddings(database: dict) -> None:
    """
    Persist the embedding database to disk as a pickle file.

    Parameters
    ----------
    database : {name: [list of np.ndarray embeddings]}
    """
    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(database, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Embeddings saved → {EMBEDDINGS_FILE}  ({len(database)} identities)")


def load_embeddings() -> dict:
    """
    Load the embedding database from disk.

    Returns
    -------
    dict  : {name: [list of np.ndarray embeddings]}
    Empty dict if the file does not exist.
    """
    if not EMBEDDINGS_FILE.exists():
        logger.warning("No embeddings file found. Run train_model.py first.")
        return {}
    with open(EMBEDDINGS_FILE, "rb") as f:
        database = pickle.load(f)
    logger.info(f"Embeddings loaded ← {EMBEDDINGS_FILE}  ({len(database)} identities)")
    return database


# ── Drawing Helpers ───────────────────────────────────────────────────────────
def draw_face_box(frame: np.ndarray,
                  x: int, y: int, w: int, h: int,
                  label: str = "",
                  score: float = 0.0,
                  color: tuple = (0, 255, 0)) -> np.ndarray:
    """
    Draw a bounding box and label on a frame in-place.

    Parameters
    ----------
    frame          : BGR frame to annotate.
    x, y, w, h     : Bounding box coordinates.
    label          : Identity name to display.
    score          : Similarity score (shown as percentage).
    color          : BGR colour tuple for the box.

    Returns
    -------
    Annotated frame (same object, modified in-place).
    """
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    if label:
        text = f"{label} ({score*100:.1f}%)" if score > 0 else label
        # Background pill for readability
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), color, -1)
        cv2.putText(frame, text,
                    (x + 3, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 0), 2, cv2.LINE_AA)
    return frame
