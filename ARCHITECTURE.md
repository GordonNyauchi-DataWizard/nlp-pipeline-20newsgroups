# Architecture — NLP Pipeline

## Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         run_pipeline.py                             │
│              (Orchestrator — runs Parts 1, 2, 3 in order)          │
└──────────┬──────────────────────┬───────────────────────┬──────────┘
           │                      │                       │
           ▼                      ▼                       ▼
  ┌─────────────────┐   ┌─────────────────┐   ┌────────────────────┐
  │  part1_classic  │   │ part2_embeddings│   │  part3_clustering  │
  │  _features.py   │   │     .py         │   │       .py          │
  └────────┬────────┘   └────────┬────────┘   └──────────┬─────────┘
           │                     │                        │
           ▼                     ▼                        ▼
  [Data Loading]        [Data Loading]           [Data Loading]
  fetch_20newsgroups    fetch_20newsgroups        fetch_20newsgroups
           │                     │                        │
           ▼                     ▼                        ▼
  [Vectorisation]       [Embedding]              [Embedding (shared)]
  CountVectorizer       SentenceTransformer       from data/embeddings.npz
  TfidfVectorizer       or LSA fallback           (or recomputes)
           │                     │                        │
           ▼                     ▼                        ▼
  [Pipelines]           [Dense classifiers]      [Elbow Analysis]
  vec → clf (4 models)  (4 models, MNB shifted)  KMeans k=2..10
           │                     │                        │
           ▼                     ▼                        ▼
  [Evaluation]          [Evaluation + Compare]   [Top-level KMeans]
  accuracy, macro-F1    Part 1 vs Part 2         K chosen by elbow
  confusion matrix      bar comparison chart     (K < 10)
           │                     │                        │
           ▼                     ▼                        ▼
  [Outputs]             [Outputs]                [Sub-clustering]
  part1_*.png/json      part2_*.png/json         2 biggest clusters
                                                  → 3 sub-clusters each
                                                          │
                                                          ▼
                                                 [LLM Labelling]
                                                 Anthropic API
                                                  or keyword fallback
                                                          │
                                                          ▼
                                                 [Topic Tree]
                                                 part3_*.txt/json/png
```

---

## Module Responsibilities

### `run_pipeline.py`
- CLI argument parsing (`--part {1,2,3,all}`)
- Calls Part 1 → 2 → 3 in sequence
- Passes Part 1 results to Part 2 for side-by-side comparison

---

### `src/part1_classic_features.py`

| Function | Purpose |
|---|---|
| `load_data()` | Fetches 20 Newsgroups train/test splits |
| `get_vectorizers()` | Returns `{name: vectorizer}` dict |
| `get_classifiers()` | Returns `{name: classifier}` dict |
| `train_evaluate()` | Builds `Pipeline(vec, clf)` for each combination, fits, predicts, returns metrics |
| `plot_confusion_matrix()` | Saves annotated heatmap |
| `plot_summary()` | Bar chart of accuracy + macro-F1 for all models |
| `top_confusion_pairs()` | Lists most commonly confused class pairs |
| `save_json()` | Serialises results to `outputs/part1_results.json` |

**Design decision:** Using `sklearn.pipeline.Pipeline` guarantees the vectoriser
is fit only on training data — preventing data leakage when the transform is
applied to the test set.

---

### `src/part2_embeddings.py`

| Function | Purpose |
|---|---|
| `get_embeddings()` | Loads from `data/embeddings.npz` cache, or calls SentenceTransformers / LSA |
| `_try_sentence_transformers()` | Encodes train+test with `all-MiniLM-L6-v2` |
| `_lsa_fallback()` | TF-IDF (100k vocab) → TruncatedSVD (384d) → L2 normalise |
| `get_classifiers()` | Same 4 classifiers as Part 1 |
| `_make_nonneg()` | Shifts dense embeddings ≥ 0 for MNB compatibility |
| `train_evaluate()` | Fits each classifier on embeddings, reports metrics |
| `plot_comparison()` | Side-by-side Macro-F1 — Part 1 TF-IDF best vs Part 2 |
| `plot_summary()` | Summary bar chart for Part 2 only |

**Caching:** Embeddings are stored as a compressed `.npz` file. This avoids
re-running the (potentially slow) encoder on every experiment.

---

### `src/part3_clustering.py`

| Function | Purpose |
|---|---|
| `load_all_embeddings()` | Loads the combined train+test embedding matrix |
| `elbow_analysis()` | Fits KMeans for k=2..10, records inertia + silhouette |
| `pick_k()` | Selects K by maximum second-derivative of inertia curve |
| `plot_elbow()` | Two-panel inertia + silhouette plot with chosen-K marker |
| `get_representative_docs()` | Returns N texts closest to a cluster centroid |
| `generate_label()` | Calls Claude API, or falls back to keyword extraction |
| `_label_via_api()` | POST to `api.anthropic.com/v1/messages` with cluster snippets |
| `_label_keyword_fallback()` | Counter-based top-word extraction (no external deps) |
| `step_a()` | Full top-level clustering pipeline (elbow → KMeans → label) |
| `step_b()` | Sub-clusters the 2 largest clusters into 3 groups each |
| `step_c()` | Renders and saves the ASCII 2-level topic tree |
| `plot_clusters_pca()` | PCA scatter of cluster assignments (5k sample) |
| `save_tree_json()` | Exports the complete tree to JSON |

---

## Data Flow

```
20 Newsgroups (sklearn)
        │
        ├─ train.data (list[str])  ─── TF-IDF Pipeline ─── MNB / LR / SVM / RF  → Part 1 metrics
        │   └─ test.data                                                  ↑
        │                                                         (leakage-free Pipeline)
        │
        ├─ all texts ─── SentenceTransformer / LSA ─── embeddings.npz (cache)
        │                                                         │
        │                                              ┌──────────┴──────────┐
        │                                              │                     │
        │                                        train portion          test portion
        │                                              │                     │
        │                                        MNB / LR / SVM / RF → Part 2 metrics
        │
        └─ all texts + all embeddings ─── KMeans(elbow K) ─── cluster labels
                                                    │
                                            top-2 clusters
                                                    │
                                            KMeans(3 sub-clusters each)
                                                    │
                                            LLM labels / keyword fallback
                                                    │
                                            2-Level Topic Tree (txt + json + plot)
```

---

## Key Design Decisions

1. **Pipeline for leakage prevention** — sklearn `Pipeline` ensures vectoriser
   vocabulary is built only from training data.

2. **Embedding cache** — embeddings are expensive to compute; caching them lets
   Parts 2 and 3 run in seconds on re-runs.

3. **Graceful fallback** — `sentence-transformers` is optional; LSA produces
   comparable-dimensional dense vectors and the rest of the pipeline is identical.

4. **Elbow K selection** — automatic (max curvature), but always capped at K < 10
   per spec. Users can override by editing `K_MAX` in `part3_clustering.py`.

5. **LLM labelling** — API call only if `ANTHROPIC_API_KEY` is available; keyword
   fallback ensures reproducibility in offline/CI environments.
