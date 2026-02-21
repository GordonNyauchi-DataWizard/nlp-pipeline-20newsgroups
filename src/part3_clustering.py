"""
Part 3 — Topic Clustering + 2-Level Topic Tree
===============================================
Step A: KMeans top-level clustering on document embeddings (K < 10 via Elbow)
Step B: Sub-clustering the 2 largest clusters into 3 sub-groups each
Step C: Display a partial 2-level topic tree

LLM labelling: uses the Anthropic API (claude-sonnet-4-6) if ANTHROPIC_API_KEY
is set; otherwise falls back to a keyword-extraction heuristic.
"""

import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_20newsgroups
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Embeddings (re-use from Part 2 or recompute)
# ─────────────────────────────────────────────────────────────────────────────
CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "embeddings.npz")


def load_all_embeddings(texts):
    """Load cached embeddings or recompute via LSA fallback."""
    if os.path.exists(CACHE_PATH):
        data = np.load(CACHE_PATH)
        X = np.vstack([data["train"], data["test"]])
        name = data["model_name"].item()
        print(f"  Loaded cached embeddings ({name}), shape: {X.shape}")
        return X, name

    # LSA fallback
    print("  Computing LSA embeddings for clustering …")
    from sklearn.preprocessing import Normalizer
    from sklearn.decomposition import TruncatedSVD

    vec = TfidfVectorizer(max_features=80_000, min_df=2, sublinear_tf=True)
    X_tfidf = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=384, random_state=42)
    X = svd.fit_transform(X_tfidf)
    X = Normalizer().fit_transform(X)
    name = "LSA-384d (fallback)"
    return X, name


# ─────────────────────────────────────────────────────────────────────────────
# Elbow method
# ─────────────────────────────────────────────────────────────────────────────
def elbow_analysis(X, k_range=range(2, 11)):
    inertias    = []
    silhouettes = []

    print("  Running elbow analysis …")
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=5,
                    max_iter=300, random_state=42)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        sil = silhouette_score(X, labels, sample_size=min(5000, len(X)), random_state=42)
        silhouettes.append(sil)
        print(f"    k={k:2d}  inertia={km.inertia_:>12.1f}  silhouette={sil:.4f}")

    return list(k_range), inertias, silhouettes


def pick_k(k_range, inertias):
    """Simple elbow: point of maximum second-derivative (curvature)."""
    diffs = np.diff(inertias)
    curvature = np.diff(diffs)
    best_idx = np.argmax(curvature) + 1      # offset for double diff
    best_k = k_range[best_idx]
    return min(best_k, 9)                    # enforce < 10


def plot_elbow(k_range, inertias, silhouettes, chosen_k, filepath):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(k_range, inertias, "bo-")
    ax1.axvline(chosen_k, color="red", linestyle="--", label=f"Chosen k={chosen_k}")
    ax1.set_xlabel("Number of clusters k")
    ax1.set_ylabel("Inertia (within-cluster SSE)")
    ax1.set_title("Elbow Method")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(k_range, silhouettes, "go-")
    ax2.axvline(chosen_k, color="red", linestyle="--", label=f"Chosen k={chosen_k}")
    ax2.set_xlabel("Number of clusters k")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette Analysis")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Elbow + Silhouette — KMeans Cluster Selection", fontsize=13)
    fig.tight_layout()
    fig.savefig(filepath, dpi=120)
    plt.close(fig)
    print(f"  Saved → {filepath}")


# ─────────────────────────────────────────────────────────────────────────────
# Cluster → representative documents
# ─────────────────────────────────────────────────────────────────────────────
def get_representative_docs(X, labels, texts, km, cluster_id, n=5):
    """Return the n texts closest to the centroid of cluster_id."""
    mask    = labels == cluster_id
    indices = np.where(mask)[0]
    centroid = km.cluster_centers_[cluster_id]
    dists    = np.linalg.norm(X[indices] - centroid, axis=1)
    top_idx  = indices[np.argsort(dists)[:n]]
    return [texts[i][:400] for i in top_idx]   # truncate for LLM prompt


# ─────────────────────────────────────────────────────────────────────────────
# LLM labelling — Anthropic API or keyword fallback
# ─────────────────────────────────────────────────────────────────────────────
def _label_via_api(docs):
    """Call Claude via Anthropic API to generate a topic label."""
    import urllib.request
    import json as _json

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return None

    snippets = "\n\n---\n\n".join(docs)
    prompt = (
        "Below are 5 text snippets from a cluster of newsgroup messages. "
        "In 3–6 words, give a concise topic label that best describes what "
        "they have in common. Reply with ONLY the label, no extra text.\n\n"
        f"{snippets}"
    )

    payload = _json.dumps({
        "model": "claude-sonnet-4-6",
        "max_tokens": 50,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        headers={
            "Content-Type":      "application/json",
            "x-api-key":         api_key,
            "anthropic-version": "2023-06-01",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = _json.loads(resp.read())
            return data["content"][0]["text"].strip()
    except Exception as e:
        print(f"    API call failed: {e}")
        return None


def _label_keyword_fallback(docs, all_texts):
    """
    Extract top TF-IDF keywords from the representative docs as a label.
    Uses a small per-cluster TF-IDF over the representative snippets.
    """
    if not docs:
        return "Unknown Topic"

    STOPWORDS = {
        "the", "a", "an", "and", "or", "is", "in", "of", "to", "it",
        "that", "this", "for", "was", "on", "are", "be", "as", "with",
        "have", "from", "he", "she", "they", "you", "we", "but", "at",
        "by", "had", "not", "his", "her", "been", "will", "one", "do",
        "there", "so", "if", "my", "can", "all", "no", "up", "about",
        "would", "what", "which", "when", "who", "how", "their", "said",
        "more", "also", "than", "its", "i", "s", "re", "get", "just",
        "has", "out", "could", "use", "like", "some", "were", "other",
        "into", "then", "your", "me", "them", "any", "our", "over",
    }

    from collections import Counter
    import re

    word_counts = Counter()
    for doc in docs:
        words = re.findall(r"\b[a-z]{4,}\b", doc.lower())
        word_counts.update(w for w in words if w not in STOPWORDS)

    top = [w for w, _ in word_counts.most_common(5)]
    return " / ".join(top[:3]) if top else "Miscellaneous"


def generate_label(docs, fallback_texts=None):
    label = _label_via_api(docs)
    if label:
        return label + " ✦"     # mark as LLM-generated
    return _label_keyword_fallback(docs, fallback_texts)


# ─────────────────────────────────────────────────────────────────────────────
# Step A — Top-level clustering
# ─────────────────────────────────────────────────────────────────────────────
def step_a(X, texts):
    print("\n── Step A: Top-level clustering ──")
    k_range, inertias, silhouettes = elbow_analysis(X[:10_000])   # sample for speed

    chosen_k = pick_k(k_range, inertias)
    print(f"\n  Elbow → chosen K = {chosen_k}")

    plot_elbow(k_range, inertias, silhouettes, chosen_k,
               os.path.join(OUTPUT_DIR, "part3_elbow.png"))

    print(f"\n  Fitting KMeans(k={chosen_k}) on full dataset …")
    km = KMeans(n_clusters=chosen_k, init="k-means++", n_init=10,
                max_iter=500, random_state=42)
    labels = km.fit_predict(X)

    cluster_sizes = {c: int((labels == c).sum()) for c in range(chosen_k)}
    print(f"  Cluster sizes: {cluster_sizes}")

    print("\n  Generating cluster labels …")
    cluster_info = {}
    for c in range(chosen_k):
        rep_docs = get_representative_docs(X, labels, texts, km, c, n=5)
        lbl      = generate_label(rep_docs, texts)
        cluster_info[c] = {
            "size":  cluster_sizes[c],
            "label": lbl,
            "rep_docs": rep_docs,
        }
        print(f"    Cluster {c:2d} (n={cluster_sizes[c]:5d}): {lbl}")

    return km, labels, cluster_info


# ─────────────────────────────────────────────────────────────────────────────
# Step B — Sub-clustering the 2 largest clusters
# ─────────────────────────────────────────────────────────────────────────────
def step_b(X, texts, labels, cluster_info):
    print("\n── Step B: Sub-clustering the 2 largest clusters ──")
    sorted_clusters = sorted(cluster_info.keys(),
                             key=lambda c: cluster_info[c]["size"], reverse=True)
    top2 = sorted_clusters[:2]

    sub_info = {}
    for parent_id in top2:
        print(f"\n  Parent cluster {parent_id} — '{cluster_info[parent_id]['label']}'"
              f"  (n={cluster_info[parent_id]['size']})")
        mask    = labels == parent_id
        indices = np.where(mask)[0]
        X_sub   = X[indices]

        sub_km = KMeans(n_clusters=3, init="k-means++", n_init=10,
                        max_iter=300, random_state=42)
        sub_labels = sub_km.fit_predict(X_sub)

        sub_clusters = {}
        for sc in range(3):
            sub_mask = sub_labels == sc
            sub_idx  = indices[sub_mask]
            rep_docs = get_representative_docs(X_sub, sub_labels, [texts[i] for i in indices],
                                               sub_km, sc, n=5)
            lbl  = generate_label(rep_docs, texts)
            size = int(sub_mask.sum())
            sub_clusters[sc] = {
                "size":  size,
                "label": lbl,
                "rep_docs": rep_docs,
            }
            print(f"    Sub-cluster {parent_id}.{sc} (n={size:5d}): {lbl}")

        sub_info[parent_id] = sub_clusters

    return sub_info


# ─────────────────────────────────────────────────────────────────────────────
# Step C — Display topic tree
# ─────────────────────────────────────────────────────────────────────────────
def step_c(cluster_info, sub_info):
    print("\n── Step C: 2-Level Topic Tree ──\n")
    lines = ["Topic Tree (partial — 2 levels shown for 2 largest clusters)\n",
             "=" * 65]

    for c_id in sorted(cluster_info.keys()):
        info = cluster_info[c_id]
        prefix = "┣━" if c_id != max(cluster_info.keys()) else "┗━"
        lines.append(f"{prefix} Cluster {c_id:2d}  [{info['size']:5d} docs]  {info['label']}")

        if c_id in sub_info:
            for sc_id in sorted(sub_info[c_id].keys()):
                sc = sub_info[c_id][sc_id]
                sc_prefix = "  ┣━" if sc_id < 2 else "  ┗━"
                lines.append(f"{sc_prefix} Sub {c_id}.{sc_id}  [{sc['size']:5d} docs]  {sc['label']}")

    tree_str = "\n".join(lines)
    print(tree_str)

    tree_path = os.path.join(OUTPUT_DIR, "part3_topic_tree.txt")
    with open(tree_path, "w", encoding="utf-8") as f:
        f.write(tree_str + "\n")
    print(f"\n  Saved → {tree_path}")
    return tree_str


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation — PCA scatter of top-level clusters
# ─────────────────────────────────────────────────────────────────────────────
def plot_clusters_pca(X, labels, cluster_info, filepath):
    print("\n  Generating PCA cluster scatter …")
    pca = PCA(n_components=2, random_state=42)
    # sample 5k points for clarity
    rng  = np.random.default_rng(42)
    idx  = rng.choice(len(X), size=min(5000, len(X)), replace=False)
    X2   = pca.fit_transform(X[idx])
    lbl2 = labels[idx]

    k    = len(cluster_info)
    cmap = plt.get_cmap("tab10", k)
    fig, ax = plt.subplots(figsize=(10, 8))
    for c in range(k):
        mask = lbl2 == c
        ax.scatter(X2[mask, 0], X2[mask, 1], s=8, alpha=0.5,
                   color=cmap(c), label=f"C{c}: {cluster_info[c]['label'][:25]}")
    ax.legend(fontsize=7, loc="upper right", markerscale=2)
    ax.set_title("KMeans Clusters — PCA Projection (5 k sample)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(filepath, dpi=120)
    plt.close(fig)
    print(f"  Saved → {filepath}")


# ─────────────────────────────────────────────────────────────────────────────
# JSON export of tree
# ─────────────────────────────────────────────────────────────────────────────
def save_tree_json(cluster_info, sub_info, filepath):
    tree = {}
    for c_id, info in cluster_info.items():
        node = {"label": info["label"], "size": info["size"], "sub_clusters": {}}
        if c_id in sub_info:
            for sc_id, sc in sub_info[c_id].items():
                node["sub_clusters"][str(sc_id)] = {
                    "label": sc["label"], "size": sc["size"]
                }
        tree[str(c_id)] = node
    with open(filepath, "w") as f:
        json.dump(tree, f, indent=2)
    print(f"  Tree JSON → {filepath}")


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("PART 3 — Topic Clustering + 2-Level Topic Tree")
    print("=" * 60)

    train = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"),
                               random_state=42)
    test  = fetch_20newsgroups(subset="test",  remove=("headers", "footers", "quotes"),
                               random_state=42)
    all_texts = list(train.data) + list(test.data)
    print(f"  Total documents: {len(all_texts):,}")

    print("\nLoading embeddings …")
    X, emb_name = load_all_embeddings(all_texts)

    # ── Step A ──
    km, labels, cluster_info = step_a(X, all_texts)

    # ── Step B ──
    sub_info = step_b(X, all_texts, labels, cluster_info)

    # ── Step C ──
    tree_str = step_c(cluster_info, sub_info)

    # ── Visualisation ──
    plot_clusters_pca(X, labels, cluster_info,
                      os.path.join(OUTPUT_DIR, "part3_clusters_pca.png"))

    # ── Save JSON ──
    save_tree_json(cluster_info, sub_info,
                   os.path.join(OUTPUT_DIR, "part3_topic_tree.json"))

    print("\n✓ Part 3 complete.")
    return cluster_info, sub_info, tree_str


if __name__ == "__main__":
    main()
