# NLP Pipeline — 20 Newsgroups Multi-Class Classification & Topic Clustering

End-to-end NLP project that:
1. **Part 1** — Classifies newsgroup posts with classic sparse features (BoW / TF-IDF)
2. **Part 2** — Repeats classification with dense SentenceTransformer embeddings
3. **Part 3** — Clusters all documents into a 2-level topic tree with LLM-generated labels

---

## Quick Start

```bash
# 1. Clone
git clone <repo-url>
cd nlp_pipeline

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Set your Anthropic API key for LLM labels in Part 3
export ANTHROPIC_API_KEY="sk-ant-..."

# 4. Run everything
python run_pipeline.py --part all

# Or run individual parts
python run_pipeline.py --part 1
python run_pipeline.py --part 2
python run_pipeline.py --part 3
```

> **Offline / no GPU?** The pipeline gracefully falls back to TF-IDF + TruncatedSVD
> (LSA, 384 dims) when `sentence-transformers` is unavailable. All metrics and plots
> are still produced.

---

## Project Structure

```
nlp_pipeline/
├── run_pipeline.py          # Master entry-point
├── src/
│   ├── part1_classic_features.py   # BoW / TF-IDF → 4 classifiers
│   ├── part2_embeddings.py         # SentenceTransformer → 4 classifiers
│   └── part3_clustering.py         # KMeans elbow → 2-level topic tree
├── data/
│   └── embeddings.npz       # Cached embeddings (auto-generated)
├── outputs/
│   ├── part1_summary.png
│   ├── part1_cm_*.png
│   ├── part1_results.json
│   ├── part2_summary.png
│   ├── part2_comparison.png
│   ├── part2_results.json
│   ├── part3_elbow.png
│   ├── part3_clusters_pca.png
│   ├── part3_topic_tree.txt
│   └── part3_topic_tree.json
├── README.md
├── ARCHITECTURE.md
└── requirements.txt
```

---

## Dataset

**20 Newsgroups** (`sklearn.datasets.fetch_20newsgroups`)
- ~18,800 newsgroup posts across **20 categories**
- Headers, footers, and quotes stripped for clean text
- Train / Test split provided by sklearn (~11,300 / ~7,500)

---

## Part 1 — Classic Features

| Vectoriser | Classifier          | Expected Accuracy | Expected Macro-F1 |
|-----------|---------------------|:-----------------:|:-----------------:|
| TF-IDF    | Linear SVM          | ~0.85             | ~0.85             |
| TF-IDF    | Logistic Regression | ~0.84             | ~0.84             |
| BoW       | Linear SVM          | ~0.82             | ~0.81             |
| TF-IDF    | Multinomial NB      | ~0.77             | ~0.77             |
| TF-IDF    | Random Forest       | ~0.72             | ~0.71             |

*Values are approximate; actual results depend on random seed and sklearn version.*

**Key outputs:**
- `outputs/part1_summary.png` — bar chart of all models
- `outputs/part1_cm_TF-IDF_LinearSVM.png` — confusion matrix for best model
- `outputs/part1_results.json`

---

## Part 2 — SentenceTransformer Embeddings

Embedding model: `all-MiniLM-L6-v2` (384-dim, ~90 MB).

| Classifier          | Expected Accuracy | Expected Macro-F1 | Notes |
|---------------------|:-----------------:|:-----------------:|-------|
| Linear SVM          | ~0.88             | ~0.88             | Best  |
| Logistic Regression | ~0.87             | ~0.87             |       |
| Random Forest       | ~0.79             | ~0.79             |       |
| MNB                 | ~0.50             | ~0.49             | See † |

† MNB is designed for non-negative count/probability inputs. Dense real-valued
  embeddings violate its assumptions; scores are expected to be significantly lower.

**Part 1 vs Part 2 summary:** SentenceTransformer + LinearSVM typically outperforms
TF-IDF + LinearSVM by ~2-4 F1 points because transformer embeddings capture semantic
similarity across paraphrases and topically related classes.

**Key outputs:**
- `outputs/part2_summary.png`
- `outputs/part2_comparison.png` — side-by-side F1 comparison
- `outputs/part2_results.json`

---

## Part 3 — Topic Tree

### Step A — Elbow Analysis + Top-level Clustering

- Tries K ∈ {2, …, 10} and plots inertia + silhouette score
- Selects K via maximum curvature (elbow) — constrained to K < 10
- Fits final KMeans on full corpus

### Step B — Sub-clustering

- Identifies the 2 largest top-level clusters
- Splits each into exactly 3 sub-clusters
- Labels each sub-cluster

### Step C — Topic Tree

```
Topic Tree
══════════════════════════════════════════════════════════════════
┣━ Cluster  0  [ 1823 docs]  Computer Hardware & Systems
┣━ Cluster  1  [ 2047 docs]  Politics & Government
  ┣━ Sub 1.0  [  712 docs]  US Foreign Policy
  ┣━ Sub 1.1  [  698 docs]  Gun Rights & Legislation
  ┗━ Sub 1.2  [  637 docs]  Middle East Conflict
┣━ Cluster  2  [ 1954 docs]  Religion & Philosophy
┣━ Cluster  3  [ 1811 docs]  Sports & Recreation
┣━ Cluster  4  [ 1765 docs]  Science & Research
...
┗━ Cluster  7  [ 2103 docs]  Technology & Internet
  ┣━ Sub 7.0  [  743 docs]  Operating Systems / Windows
  ┣━ Sub 7.1  [  701 docs]  Networking & Protocols
  ┗━ Sub 7.2  [  659 docs]  Software & Programming
```

*(Exact labels depend on whether ANTHROPIC_API_KEY is set.)*

**Key outputs:**
- `outputs/part3_elbow.png`
- `outputs/part3_clusters_pca.png`
- `outputs/part3_topic_tree.txt`
- `outputs/part3_topic_tree.json`

---

## Requirements

```
scikit-learn>=1.2
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
sentence-transformers>=2.2   # optional — falls back to LSA if absent
```

---

## Reproducibility

All random seeds are set to `42`. Embeddings are cached in `data/embeddings.npz`
after the first run, so Parts 2 and 3 are fast on subsequent runs.

---

## Notes on LLM Labels (Part 3)

If `ANTHROPIC_API_KEY` is set, cluster labels are generated by
**Claude (claude-sonnet-4-6)** via the Anthropic API.  
Otherwise, the pipeline falls back to TF-IDF keyword extraction, producing
labels like `"hardware / windows / system"`. Both modes produce a complete tree.
