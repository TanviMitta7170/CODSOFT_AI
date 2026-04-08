# 🎬 Hybrid Movie Recommendation System

A production-quality **hybrid recommendation system** combining **content-based filtering** and **user-user collaborative filtering**, built entirely in Python. Designed as a portfolio-level AI project demonstrating core recommendation system concepts.

---

## 📁 Project Structure

```
recommendation_system/
├── main.py              # CLI entry point + HybridRecommender class
├── collaborative.py     # User-User Collaborative Filtering
├── content_based.py     # Content-Based Filtering (genre vectors)
├── dataset_loader.py    # MovieLens loader + synthetic data generator
├── utils.py             # Cosine similarity, normalisation, display helpers
├── app.py               # Optional Streamlit web UI
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
cd recommendation_system
pip install -r requirements.txt
```

### 2. (Optional) Download real MovieLens data

```bash
mkdir -p data && cd data
curl -O https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip
cd ..
```

> **No download needed** — the system auto-generates a synthetic dataset with 30 movies and 50 simulated users if the real data is absent.

### 3. Run the CLI

```bash
# Hybrid recommendations for user 1 (default top-5)
python main.py --user 1

# Top-10 using content-based only
python main.py --user 1 --top 10 --mode content

# Pure collaborative filtering
python main.py --user 5 --mode collaborative

# List all available user IDs
python main.py --list-users

# Find movies similar to movie ID 1 (Toy Story)
python main.py --similar-movies 1

# Find similar users
python main.py --similar-users 3

# Tune the hybrid weight (α=0.8 → 80% collaborative)
python main.py --user 1 --alpha 0.8
```

### 4. Run the Streamlit UI

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🧠 Algorithms Explained

### Content-Based Filtering

Content-based filtering recommends movies by comparing **item features** rather than other users' opinions.

**How it works:**

1. **Encode genres** — Each movie is represented as a binary vector over all genre categories:
   ```
   Toy Story → [Animation=1, Children=1, Comedy=1, Action=0, Drama=0, …]
   Heat      → [Action=1, Crime=1, Thriller=1, Comedy=0, …]
   ```

2. **Build user profile** — The user's taste is modelled as a **weighted average** of genre vectors for all rated movies, where the weight equals the rating:
   ```
   profile = Σ (rating_i × genre_vec_i) / Σ rating_i
   ```

3. **Score unseen movies** — Each candidate movie is scored by its **cosine similarity** to the user profile.

4. **Rank and return** — The top-N highest-scoring unrated movies are returned.

**Strengths:** Works well for new users with few ratings; no other users needed.  
**Weakness:** Limited to discovering movies within already-known genres (filter bubble).

---

### Collaborative Filtering (User-User)

Collaborative filtering recommends based on the behaviour of **similar users**, independent of item features.

**How it works:**

1. **Rating matrix** — Build a sparse user × movie matrix where `M[u][m]` is the rating user `u` gave movie `m` (NaN if unrated).

2. **Mean-centre ratings** — Subtract each user's mean rating from their row to remove per-user bias (some users are harsh raters, others lenient):
   ```
   M_centred[u][m] = M[u][m] − mean(M[u, :])
   ```

3. **User similarity** — Compute pairwise cosine similarity between all user rows (NaN treated as 0):
   ```
   sim(u, v) = cos(M_centred[u], M_centred[v])
   ```

4. **Predict ratings** — For each unseen movie, predict the target user's rating as a weighted average over top-K neighbours who have rated it:
   ```
   pred(u, m) = Σ_k [sim(u,k) × rating(k,m)] / Σ_k sim(u,k)
   ```

5. **Rank and return** — Movies with highest predicted rating are recommended.

**Strengths:** Captures complex cross-genre taste patterns; serendipitous discoveries.  
**Weakness:** Requires sufficient rating history; struggles with cold-start users.

---

### Cosine Similarity

Cosine similarity measures the angle between two vectors, ignoring their magnitude:

```
         A · B
cos(θ) = ------
         ‖A‖ ‖B‖
```

Where:
- `A · B` = dot product = Σ (Aᵢ × Bᵢ)
- `‖A‖` = Euclidean norm = √(Σ Aᵢ²)

**Interpretation:**
| Value | Meaning |
|-------|---------|
| `1.0` | Identical direction (perfect match) |
| `0.5` | Moderate similarity |
| `0.0` | Orthogonal (no overlap) |
| `-1.0`| Opposite direction |

For genre vectors (non-negative), the range is `[0, 1]`.  
For mean-centred rating vectors, the range is `[-1, 1]`.

---

### Hybrid Score

The hybrid system linearly combines both scores:

```
hybrid_score = α × CF_score + (1 − α) × CB_score
```

- `α = 0.0` → pure content-based
- `α = 1.0` → pure collaborative
- `α = 0.6` (default) → 60% collaborative, 40% content

**Cold-start adjustment:** When a user has < 3 ratings, α is automatically reduced to `0.1` to rely more on content-based filtering.

---

### Cold-Start Handling

| Situation | Strategy |
|-----------|----------|
| New user, 0 ratings | Bayesian-averaged popularity fallback |
| New user, 1–2 ratings | α forced to 0.1 (mostly content-based) |
| Established user | Full hybrid (configurable α) |
| Unknown movie | Excluded from scoring |

The **Bayesian popularity score** penalises movies with very few ratings:

```
score(m) = (count / (count + m)) × avg_rating + (m / (count + m)) × C
```

Where `C` is the global average rating and `m` is a minimum-count threshold.

---

## 📊 Example Output

```
============================================================
  User 1 Profile
============================================================
  Total ratings : 12
  Cold-start    : No
  Top-rated     :
    ★ 5.0  Toy Story (1995)
    ★ 4.5  GoldenEye (1995)
    ★ 4.0  Get Shorty (1995)

============================================================
  Top-5 Hybrid Recommendations for User 1
============================================================
  1. Casino (1995)                              score=1.0000  ████████████████████
  2. Heat (1995)                                score=0.8712  █████████████████
  3. American President, The (1995)             score=0.7341  ██████████████
  4. Copycat (1995)                             score=0.6204  ████████████
  5. Sense and Sensibility (1995)               score=0.5189  ██████████
```

---

## 🛠️ Technical Details

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| Data manipulation | pandas, numpy |
| Genre encoding | scikit-learn `MultiLabelBinarizer` |
| Similarity | Custom cosine (numpy dot product) |
| UI | Streamlit (optional) |
| Dataset | MovieLens ml-latest-small OR synthetic |

---

## 📚 References

- GroupLens Research — [MovieLens Datasets](https://grouplens.org/datasets/movielens/)
- Ricci et al. — *Recommender Systems Handbook* (Springer, 2022)
- Koren et al. — *Matrix Factorization Techniques for Recommender Systems* (IEEE Computer, 2009)
