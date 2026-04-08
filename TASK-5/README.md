# 🎭 Face Detection + Recognition System

> **AI/ML Portfolio Project** — Built with OpenCV, NumPy, and optional deep embeddings.  
> Real-time face detection (Haar Cascade) + identity recognition (cosine similarity over LBP / dlib embeddings).

---

## 📁 Folder Structure

```
face_recognition_ai/
│
├── capture_faces.py     ← Dataset capture mode (webcam → dataset/)
├── train_model.py       ← Embedding generation (dataset/ → models/)
├── recognize.py         ← Real-time recognition (webcam + live matching)
├── utils.py             ← Shared: detection, embeddings, similarity, I/O
│
├── dataset/             ← Auto-created; one sub-folder per identity
│   └── Alice/
│       ├── Alice_0000.jpg
│       └── ...
│
├── models/              ← Auto-created
│   └── embeddings.pkl   ← Serialised embedding database
│
├── screenshots/         ← Auto-created when you press S in recognize.py
│
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Capture face images

```bash
# Capture 60 images of "Alice"
python capture_faces.py --name Alice --count 60

# Capture images of a second person
python capture_faces.py --name Bob --count 60
```

**Controls inside the capture window:**  
`SPACE / Enter` → manual capture one frame  
`A` → toggle auto-capture (captures every frame that has exactly 1 face)  
`Q` → quit early

### 3. Train (generate embeddings)

```bash
python train_model.py
# or with deep embeddings (requires face-recognition library):
python train_model.py --method deep
```

### 4. Recognise faces in real time

```bash
python recognize.py
# Tune the similarity threshold:
python recognize.py --threshold 0.72
```

**Controls inside the recognition window:**  
`Q` → quit  
`S` → save screenshot  
`T` → raise threshold by 0.05  
`Y` → lower threshold by 0.05

---

## 🧠 Pipeline Explained

```
Webcam Frame
    │
    ▼
┌─────────────────────────┐
│  Haar Cascade Detector  │  ← Slides a small window across the frame at
│  (Face Detection)       │    multiple scales; votes across weak classifiers.
│                         │    Output: (x, y, w, h) bounding boxes
└──────────┬──────────────┘
           │  Crop + Align ROI (+ 10 % padding, resize to 128×128)
           ▼
┌─────────────────────────┐
│  Embedding Generator    │  ← Converts a face image into a compact numerical
│  LBP Histogram (4×4)    │    vector that represents the face's unique features.
│  or dlib 128-d deep emb │    LBP mode: 4096-d L2-normalised histogram.
└──────────┬──────────────┘    Deep mode: 128-d landmark-based descriptor.
           │
           ▼
┌─────────────────────────┐
│  Cosine Similarity      │  ← Compare query embedding against every stored
│  Matching               │    embedding. Pick the identity with highest score.
└──────────┬──────────────┘
           │
           ▼
   Name + Confidence
   (or "Unknown" if score < threshold)
```

---

## 📐 Face Detection vs Face Recognition

| | Face Detection | Face Recognition |
|---|---|---|
| **Question** | *"Where is a face?"* | *"Whose face is this?"* |
| **Output** | Bounding boxes (x, y, w, h) | Identity label + confidence |
| **Algorithm** | Haar Cascade (classical) | Embedding + cosine similarity |
| **Training data needed?** | No (pre-trained cascade) | Yes (your dataset) |
| **Speed** | Very fast | Depends on embedding method |

---

## 📏 How Cosine Similarity Works

Given two embedding vectors **A** and **B**:

```
cosine_similarity(A, B) = (A · B) / (|A| × |B|)
```

- **Score = 1.0** → vectors point in the same direction → **same person**  
- **Score = 0.0** → vectors are perpendicular → **unrelated people**  
- **Score < 0** → opposite directions → very different faces

**Why cosine over Euclidean distance?**  
Cosine similarity is scale-invariant — it measures *direction*, not magnitude.  
Two embeddings of the same face taken in different lighting will have different magnitudes but similar directions, making cosine more robust.

**Threshold tuning guide:**

| Threshold | Behaviour |
|---|---|
| 0.60 – 0.70 | Permissive — fewer false negatives, more false positives |
| 0.72 – 0.78 | Balanced (recommended starting point) |
| 0.80 – 0.90 | Strict — fewer false positives, may miss true matches |

---

## 🚀 Optional: Deep Embeddings (FaceNet / dlib)

For higher accuracy, install the `face-recognition` library which uses dlib's
ResNet-based 128-dimensional embeddings (architecturally similar to FaceNet):

```bash
# Linux / macOS:
pip install cmake dlib face-recognition

# Windows (requires Visual Studio Build Tools):
pip install cmake
pip install dlib
pip install face-recognition
```

Then pass `--method deep` to both scripts:

```bash
python train_model.py  --method deep
python recognize.py    --method deep
```

The deep model produces significantly more discriminative embeddings than LBP,
especially across lighting, pose, and expression changes.

---

## 🛠️ Cross-Platform Compatibility

| Platform | Status | Notes |
|---|---|---|
| **Linux** | ✅ | Tested on Ubuntu 22.04 |
| **macOS** | ✅ | Requires Homebrew cmake for deep mode |
| **Windows** | ✅ | Use `--camera 1` if camera 0 fails |

---

## 📊 Example Output

```
18:32:01 [INFO] Haar Cascade face detector loaded.
18:32:01 [INFO] Embeddings loaded ← models/embeddings.pkl  (2 identities)
18:32:01 [INFO] Loaded 2 identit(ies): ['Alice', 'Bob']

[Live window shows bounding boxes]
  Alice  (94.2%)   ← green box
  Bob    (87.6%)   ← green box
  Unknown (61.1%)  ← red box
```

---

## 📚 Key Concepts & Further Reading

- **Haar Cascade** — Viola-Jones (2001): rapid object detection using simple rectangular features
- **LBP (Local Binary Pattern)** — texture descriptor based on local pixel comparisons
- **FaceNet** — Schroff et al. (2015): deep CNN for face embedding generation
- **ArcFace** — Deng et al. (2019): state-of-the-art additive angular margin loss for face recognition
- **Cosine Similarity** — standard metric for comparing high-dimensional embeddings

---

## 👤 Author

Built as a **CS / AI portfolio project** demonstrating:
- Classical computer vision (Haar Cascade, LBP)
- Deep learning integration (dlib / FaceNet embeddings)
- Real-time video processing with OpenCV
- Clean, modular, production-grade Python code
