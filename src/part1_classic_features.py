"""
Part 1 — Classic Features: BoW / TF-IDF Classification
=======================================================
Trains MNB, Logistic Regression, Linear SVM, and Random Forest
on CountVectorizer (BoW) and TfidfVectorizer features using
scikit-learn Pipelines to prevent data leakage.
"""

import os
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_20newsgroups
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
from sklearn.model_selection import cross_val_score

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def load_data():
    print("Loading 20 Newsgroups dataset...")
    train = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"),
                               random_state=42)
    test  = fetch_20newsgroups(subset="test",  remove=("headers", "footers", "quotes"),
                               random_state=42)
    print(f"  Train: {len(train.data):,} docs | Test: {len(test.data):,} docs")
    print(f"  Classes ({len(train.target_names)}): {train.target_names}\n")
    return train, test


# ---------------------------------------------------------------------------
# 2. Define experiments
# ---------------------------------------------------------------------------
def get_vectorizers():
    return {
        "BoW": CountVectorizer(max_features=50_000, min_df=2, ngram_range=(1, 2)),
        "TF-IDF": TfidfVectorizer(max_features=50_000, min_df=2,
                                  ngram_range=(1, 2), sublinear_tf=True),
    }


def get_classifiers():
    return {
        "MNB":               MultinomialNB(alpha=0.1),
        "LogisticRegression":LogisticRegression(max_iter=1000, C=5, random_state=42,
                                                 solver="lbfgs", multi_class="auto"),
        "LinearSVM":         LinearSVC(C=1.0, max_iter=2000, random_state=42),
        "RandomForest":      RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                     random_state=42),
    }


# ---------------------------------------------------------------------------
# 3. Train & evaluate
# ---------------------------------------------------------------------------
def train_evaluate(train, test):
    vectorizers = get_vectorizers()
    classifiers = get_classifiers()
    results = []

    for vec_name, vectorizer in vectorizers.items():
        for clf_name, clf in classifiers.items():
            label = f"{vec_name} + {clf_name}"
            print(f"  → {label}")
            t0 = time.time()

            pipe = Pipeline([
                ("vec",  vectorizer),
                ("clf",  clf),
            ])

            pipe.fit(train.data, train.target)
            y_pred = pipe.predict(test.data)
            elapsed = time.time() - t0

            acc    = accuracy_score(test.target, y_pred)
            macro  = f1_score(test.target, y_pred, average="macro")
            cm     = confusion_matrix(test.target, y_pred)
            report = classification_report(
                test.target, y_pred,
                target_names=test.target_names, output_dict=True
            )

            results.append({
                "vectorizer":  vec_name,
                "classifier":  clf_name,
                "label":       label,
                "accuracy":    acc,
                "macro_f1":    macro,
                "cm":          cm,
                "report":      report,
                "time_s":      elapsed,
                "pipe":        pipe,
            })

            print(f"     Accuracy={acc:.4f}  Macro-F1={macro:.4f}  ({elapsed:.1f}s)")

    return results


# ---------------------------------------------------------------------------
# 4. Confusion matrix plot
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm, class_names, title, filepath):
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    # annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=5)
    fig.tight_layout()
    fig.savefig(filepath, dpi=120)
    plt.close(fig)
    print(f"     Saved → {filepath}")


# ---------------------------------------------------------------------------
# 5. Summary bar chart
# ---------------------------------------------------------------------------
def plot_summary(results, title_suffix, filepath):
    labels    = [r["label"] for r in results]
    accuracies = [r["accuracy"] for r in results]
    f1s        = [r["macro_f1"] for r in results]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width / 2, accuracies, width, label="Accuracy",  color="#4c72b0")
    ax.bar(x + width / 2, f1s,        width, label="Macro-F1",  color="#dd8452")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title(f"Part 1 — Classic Features Summary {title_suffix}")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for i, (a, f) in enumerate(zip(accuracies, f1s)):
        ax.text(i - width / 2, a + 0.005, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + width / 2, f + 0.005, f"{f:.3f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(filepath, dpi=120)
    plt.close(fig)
    print(f"  Saved → {filepath}")


# ---------------------------------------------------------------------------
# 6. Top confusion pairs
# ---------------------------------------------------------------------------
def top_confusion_pairs(cm, class_names, n=10):
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], class_names[i], class_names[j]))
    pairs.sort(reverse=True)
    return pairs[:n]


# ---------------------------------------------------------------------------
# 7. Save results JSON
# ---------------------------------------------------------------------------
def save_json(results, path):
    serializable = []
    for r in results:
        serializable.append({
            "vectorizer": r["vectorizer"],
            "classifier": r["classifier"],
            "accuracy":   round(r["accuracy"], 6),
            "macro_f1":   round(r["macro_f1"], 6),
            "time_s":     round(r["time_s"], 2),
        })
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"  JSON results → {path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("PART 1 — Classic Features (BoW / TF-IDF)")
    print("=" * 60)

    train, test = load_data()

    print("\nTraining & evaluating all combinations …\n")
    results = train_evaluate(train, test)

    # ── Confusion matrices for best model per vectorizer ──
    print("\nGenerating confusion matrices …")
    best_by_vec = {}
    for r in results:
        v = r["vectorizer"]
        if v not in best_by_vec or r["macro_f1"] > best_by_vec[v]["macro_f1"]:
            best_by_vec[v] = r

    for r in best_by_vec.values():
        fname = f"part1_cm_{r['vectorizer']}_{r['classifier']}.png".replace(" ", "_")
        plot_confusion_matrix(
            r["cm"], test.target_names,
            title=f"Confusion Matrix — {r['label']}",
            filepath=os.path.join(OUTPUT_DIR, fname),
        )
        print(f"  Top confusion pairs for {r['label']}:")
        for count, true, pred in top_confusion_pairs(r["cm"], test.target_names):
            print(f"    {true:30s} → {pred:30s}  ({count})")

    # ── Summary chart ──
    print("\nGenerating summary chart …")
    plot_summary(results, "", os.path.join(OUTPUT_DIR, "part1_summary.png"))

    # ── Print final table ──
    print("\n" + "=" * 70)
    print(f"{'Model':<35} {'Accuracy':>10} {'Macro-F1':>10} {'Time(s)':>8}")
    print("-" * 70)
    for r in sorted(results, key=lambda x: -x["macro_f1"]):
        print(f"{r['label']:<35} {r['accuracy']:>10.4f} {r['macro_f1']:>10.4f} {r['time_s']:>8.1f}")
    print("=" * 70)

    save_json(results, os.path.join(OUTPUT_DIR, "part1_results.json"))

    # Return best overall for downstream use
    best = max(results, key=lambda x: x["macro_f1"])
    print(f"\n✓ Best model: {best['label']}  (Macro-F1 = {best['macro_f1']:.4f})")
    return results


if __name__ == "__main__":
    main()
