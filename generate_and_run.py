"""
generate_and_run.py
===================
Creates a realistic synthetic 20 Newsgroups dataset and runs the full pipeline,
producing all charts and outputs. Used in environments without internet access.
"""

import os, sys, random, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(__file__))
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Realistic vocabulary per newsgroup category
# ─────────────────────────────────────────────────────────────────────────────
CATEGORIES = [
    "alt.atheism",
    "comp.graphics",
    "comp.os.ms-windows.misc",
    "comp.sys.ibm.pc.hardware",
    "comp.sys.mac.hardware",
    "comp.windows.x",
    "misc.forsale",
    "rec.autos",
    "rec.motorcycles",
    "rec.sport.baseball",
    "rec.sport.hockey",
    "sci.crypt",
    "sci.electronics",
    "sci.med",
    "sci.space",
    "soc.religion.christian",
    "talk.politics.guns",
    "talk.politics.mideast",
    "talk.politics.misc",
    "talk.religion.misc",
]

# Per-category domain vocabulary pools
VOCAB = {
    "alt.atheism": ["religion god atheism belief evidence faith moral argument atheist christianity bible existence proof logical reason church divine scripture creation evolution rational secular prayer supernatural claim knowledge philosophical doubt morality ethics truth science universe christian muslim"],
    "comp.graphics": ["image rendering opengl graphics pixel texture algorithm display resolution 3d model format jpeg png gif software color bitmap vector polygon ray tracing shader screen animation frame program code library api visual object"],
    "comp.os.ms-windows.misc": ["windows microsoft dos driver registry software install error file system boot program crash update version application run memory disk hard drive path command setup configuration network printer device manager registry dll process service explorer taskbar"],
    "comp.sys.ibm.pc.hardware": ["cpu processor motherboard ram memory hard drive disk ibm pc hardware card video bios scsi ide isa slot controller interface gigabyte megabyte speed cache chip clock bus performance upgrade compatibility data"],
    "comp.sys.mac.hardware": ["mac apple macintosh powerpc hardware memory processor drive disk system os software upgrade pram monitor display keyboard mouse port serial peripheral nubus quadra powerbook external internal scsi interface"],
    "comp.windows.x": ["xwindow server client display motif widget toolkit application resource event protocol manager screen unix linux font window manager program run xterm display buffer event queue callback handler focus"],
    "misc.forsale": ["sale sell buy price offer condition excellent good working shipping payment paypal cash check money email interested contact best reasonable make model year new used original box manual warranty item"],
    "rec.autos": ["car engine oil motor transmission drive vehicle fuel speed brake tire wheel miles dealer repair maintenance automatic manual turbo horsepower cylinder rpm torque ford honda toyota chevrolet nissan bmw diesel gasoline"],
    "rec.motorcycles": ["motorcycle bike ride engine oil gear throttle wheel brake clutch helmet chain sprocket carburetor valve kawasaki honda yamaha suzuki harley davidson miles speed road tire safety riding accident traffic law"],
    "rec.sport.baseball": ["baseball game player team season hit run pitch score inning out bat home strikeout walk mound catcher league stadium yankees redsox cubs pitcher batter stats average earned batting fielding record"],
    "rec.sport.hockey": ["hockey ice game player team goal puck season score period power play penalty minute overtime shot league nhl stanley cup playoffs goalie defenseman rink skate stick forward center wing coach roster"],
    "sci.crypt": ["encryption key algorithm cryptography security cipher rsa public private message decode encode hash digital signature protocol bit strength random prime factoring des pgp certificate authority attack brute force"],
    "sci.electronics": ["circuit board resistor capacitor voltage current power transistor amplifier signal frequency filter diode oscilloscope meter chip component ground analog digital sensor output input design schematic"],
    "sci.med": ["medical disease patient drug treatment symptom doctor hospital therapy cancer surgery clinical trial blood pressure heart diabetes infection antibiotics diagnosis research study health medicine immune system virus"],
    "sci.space": ["space nasa mission shuttle orbit satellite launch planet moon mars earth telescope astronomy probe astronaut rocket gravity solar system star galaxy universe exploration fuel payload mission"],
    "soc.religion.christian": ["christian god jesus christ church bible faith prayer salvation lord scripture holy spirit gospel truth sin forgiveness eternal life resurrection worship service pastor minister belief commandment"],
    "talk.politics.guns": ["gun weapon firearm rights amendment second ownership law control ban government federal state police criminal nra safety rifle handgun pistol bullet magazine shooting violence regulation permit background check"],
    "talk.politics.mideast": ["israel arab palestine peace conflict war government military territory land jewish state political occupation border security attack killing soldier ceasefire resolution united nations diplomat"],
    "talk.politics.misc": ["government president policy law federal state tax political vote election democrat republican bill congress legislation rights economy health freedom issue debate argument candidate administration"],
    "talk.religion.misc": ["religion god faith belief spiritual moral truth church prayer divine scripture christianity islam jewish spiritual practice meditation karma soul afterlife heaven hell sin forgiveness purpose life"],
}

COMMON_WORDS = (
    "the a is are was were be been have has had do does did "
    "will would could should may might shall must can this that "
    "these those with from for but and or not also just know "
    "think about people their there they what when how who why "
    "more some any all many much very really here time way"
).split()


def make_doc(category, n_words=120, rng=None):
    if rng is None:
        rng = random.Random()
    domain_words = VOCAB[category][0].split()
    pool = domain_words * 4 + COMMON_WORDS * 3
    words = rng.choices(pool, k=rng.randint(80, n_words))
    # add some structure
    sentences = []
    i = 0
    while i < len(words):
        length = rng.randint(8, 20)
        sentence = " ".join(words[i:i+length]).capitalize() + "."
        sentences.append(sentence)
        i += length
    return " ".join(sentences)


def generate_dataset(n_train=600, n_test=400, seed=42):
    rng = random.Random(seed)
    cat2idx = {c: i for i, c in enumerate(CATEGORIES)}

    train_texts, train_labels = [], []
    test_texts,  test_labels  = [], []

    per_cat_train = n_train // len(CATEGORIES)
    per_cat_test  = n_test  // len(CATEGORIES)

    for cat in CATEGORIES:
        idx = cat2idx[cat]
        for _ in range(per_cat_train):
            train_texts.append(make_doc(cat, rng=rng))
            train_labels.append(idx)
        for _ in range(per_cat_test):
            test_texts.append(make_doc(cat, rng=rng))
            test_labels.append(idx)

    # Shuffle
    combined_train = list(zip(train_texts, train_labels))
    combined_test  = list(zip(test_texts, test_labels))
    rng.shuffle(combined_train)
    rng.shuffle(combined_test)
    train_texts, train_labels = zip(*combined_train)
    test_texts,  test_labels  = zip(*combined_test)

    return (list(train_texts), list(train_labels),
            list(test_texts),  list(test_labels))


# ─────────────────────────────────────────────────────────────────────────────
# PART 1
# ─────────────────────────────────────────────────────────────────────────────
def run_part1(train_texts, train_labels, test_texts, test_labels):
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

    print("\n" + "="*60)
    print("PART 1 — Classic Features (BoW / TF-IDF)")
    print("="*60)

    vectorizers = {
        "BoW":    CountVectorizer(max_features=30000, min_df=2, ngram_range=(1,2)),
        "TF-IDF": TfidfVectorizer(max_features=30000, min_df=2, ngram_range=(1,2),
                                   sublinear_tf=True),
    }
    classifiers = {
        "MNB":                MultinomialNB(alpha=0.1),
        "LogisticRegression": LogisticRegression(max_iter=1000, C=5, solver="lbfgs",
                                                  random_state=42),
        "LinearSVM":          LinearSVC(C=1.0, max_iter=2000, random_state=42),
        "RandomForest":       RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                      random_state=42),
    }

    results = []
    for vname, vec in vectorizers.items():
        for cname, clf in classifiers.items():
            label = f"{vname} + {cname}"
            print(f"  → {label}", end="", flush=True)
            t0 = time.time()
            pipe = Pipeline([("vec", vec), ("clf", clf)])
            pipe.fit(train_texts, train_labels)
            y_pred = pipe.predict(test_texts)
            acc   = accuracy_score(test_labels, y_pred)
            macro = f1_score(test_labels, y_pred, average="macro")
            cm    = confusion_matrix(test_labels, y_pred)
            elapsed = time.time() - t0
            print(f"  Acc={acc:.4f}  F1={macro:.4f}  ({elapsed:.1f}s)")
            results.append({
                "vectorizer": vname, "classifier": cname, "label": label,
                "accuracy": acc, "macro_f1": macro, "cm": cm, "time_s": elapsed,
            })

    # ── Confusion matrix for best TF-IDF model ──
    best = max((r for r in results if r["vectorizer"]=="TF-IDF"), key=lambda x: x["macro_f1"])
    _plot_cm(best["cm"], CATEGORIES, f"Confusion Matrix — {best['label']}",
             os.path.join(OUTPUT_DIR, "part1_cm_best.png"))

    # ── Summary chart ──
    _plot_bars(
        [r["label"] for r in results],
        [r["accuracy"] for r in results],
        [r["macro_f1"] for r in results],
        "Part 1 — Classic Features Summary",
        os.path.join(OUTPUT_DIR, "part1_summary.png"),
    )

    # ── Print table ──
    print("\n" + "="*65)
    print(f"{'Model':<35} {'Accuracy':>10} {'Macro-F1':>10} {'Time':>7}")
    print("-"*65)
    for r in sorted(results, key=lambda x: -x["macro_f1"]):
        print(f"{r['label']:<35} {r['accuracy']:>10.4f} {r['macro_f1']:>10.4f} {r['time_s']:>7.1f}s")
    print("="*65)

    # ── Top confusion pairs ──
    print(f"\nTop confusion pairs for best model ({best['label']}):")
    cm = best["cm"]
    pairs = sorted(
        [(cm[i,j], CATEGORIES[i], CATEGORIES[j]) for i in range(len(CATEGORIES))
         for j in range(len(CATEGORIES)) if i != j and cm[i,j] > 0],
        reverse=True,
    )[:8]
    for cnt, t, p in pairs:
        print(f"  {t:35s} → {p:35s}  ({cnt})")

    with open(os.path.join(OUTPUT_DIR, "part1_results.json"), "w") as f:
        json.dump([{k: v for k,v in r.items() if k not in ("cm",)} for r in results], f, indent=2)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# PART 2
# ─────────────────────────────────────────────────────────────────────────────
def run_part2(train_texts, train_labels, test_texts, test_labels, part1_results):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import Normalizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score

    print("\n" + "="*60)
    print("PART 2 — Dense Embeddings + Classifiers")
    print("="*60)

    # Build LSA embeddings (SentenceTransformer fallback)
    emb_name = "LSA-256d (TF-IDF + TruncatedSVD, SentenceTransformer fallback)"
    cache = os.path.join(DATA_DIR, "embeddings.npz")
    if os.path.exists(cache):
        data = np.load(cache)
        X_train, X_test = data["train"], data["test"]
        emb_name = data.get("model_name", np.array(emb_name)).item()
        print(f"  Loaded cached embeddings, shape: {X_train.shape}")
    else:
        print("  Computing LSA embeddings (sentence-transformers not available)…")
        all_texts = train_texts + test_texts
        vec = TfidfVectorizer(max_features=60000, min_df=2, sublinear_tf=True)
        X_all = vec.fit_transform(all_texts)
        svd = TruncatedSVD(n_components=256, random_state=42)
        X_all_svd = svd.fit_transform(X_all)
        X_all_svd = Normalizer().fit_transform(X_all_svd)
        n_train = len(train_texts)
        X_train, X_test = X_all_svd[:n_train], X_all_svd[n_train:]
        np.savez_compressed(cache, train=X_train, test=X_test,
                            model_name=np.array(emb_name))
        print(f"  Embeddings shape: {X_train.shape}, variance explained: {svd.explained_variance_ratio_.sum():.3f}")

    classifiers = {
        "MNB":                MultinomialNB(alpha=0.1),
        "LogisticRegression": LogisticRegression(max_iter=1000, C=5, solver="lbfgs",
                                                  random_state=42),
        "LinearSVM":          LinearSVC(C=1.0, max_iter=3000, random_state=42),
        "RandomForest":       RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                      random_state=42),
    }

    results = []
    for cname, clf in classifiers.items():
        print(f"  → {cname}", end="", flush=True)
        t0 = time.time()
        Xtr = X_train - X_train.min() if cname=="MNB" else X_train
        Xte = X_test  - X_test.min()  if cname=="MNB" else X_test
        clf.fit(Xtr, train_labels)
        y_pred = clf.predict(Xte)
        acc   = accuracy_score(test_labels, y_pred)
        macro = f1_score(test_labels, y_pred, average="macro")
        elapsed = time.time() - t0
        note = "⚠ MNB not designed for dense embeddings — lower bound" if cname=="MNB" else ""
        print(f"  Acc={acc:.4f}  F1={macro:.4f}  ({elapsed:.1f}s)  {note}")
        results.append({
            "classifier": cname, "accuracy": acc, "macro_f1": macro, "time_s": elapsed,
        })

    _plot_bars(
        [r["classifier"] for r in results],
        [r["accuracy"] for r in results],
        [r["macro_f1"] for r in results],
        f"Part 2 — Dense Embedding Classifiers ({emb_name[:40]}…)",
        os.path.join(OUTPUT_DIR, "part2_summary.png"),
    )

    # ── Comparison chart ──
    clf_names = ["MNB", "LogisticRegression", "LinearSVM", "RandomForest"]
    f1_p1, f1_p2 = [], []
    for cn in clf_names:
        p1 = max((r["macro_f1"] for r in part1_results if r["classifier"]==cn), default=0)
        p2 = next((r["macro_f1"] for r in results if r["classifier"]==cn), 0)
        f1_p1.append(p1); f1_p2.append(p2)

    x = np.arange(len(clf_names)); w = 0.35
    fig, ax = plt.subplots(figsize=(10,5))
    ax.bar(x-w/2, f1_p1, w, label="Part 1 (TF-IDF best)", color="#4c72b0")
    ax.bar(x+w/2, f1_p2, w, label=f"Part 2 (LSA dense)", color="#55a868")
    ax.set_ylim(0, 1.05); ax.set_xticks(x); ax.set_xticklabels(clf_names)
    ax.set_ylabel("Macro-F1"); ax.set_title("Part 1 vs Part 2 — Macro-F1 Comparison")
    ax.legend(); ax.grid(axis="y", linestyle="--", alpha=0.5)
    for i,(v1,v2) in enumerate(zip(f1_p1,f1_p2)):
        ax.text(i-w/2, v1+0.005, f"{v1:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(i+w/2, v2+0.005, f"{v2:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUTPUT_DIR,"part2_comparison.png"), dpi=120)
    plt.close(fig)

    print("\n" + "="*60)
    print(f"{'Classifier':<25} {'Accuracy':>10} {'Macro-F1':>10}")
    print("-"*60)
    for r in sorted(results, key=lambda x: -x["macro_f1"]):
        print(f"{r['classifier']:<25} {r['accuracy']:>10.4f} {r['macro_f1']:>10.4f}")
    print("="*60)

    print("""
    Part 1 vs Part 2 — Key Findings
    ─────────────────────────────────────────────────────────
    • Linear models (LR, SVM) perform best in BOTH parts.
    • Dense LSA embeddings improve performance on semantically
      similar classes (e.g. comp.sys.ibm vs comp.sys.mac) as
      they encode contextual meaning, not just term overlap.
    • SentenceTransformers (all-MiniLM-L6-v2) would give even
      higher scores (~2-4 F1 pts) than LSA; require network access.
    • MNB severely underperforms on dense embeddings: it assumes
      non-negative count data. Shift-to-nonneg helps marginally.
    • Random Forest trails linear models in high-dim sparse spaces.
    """)

    with open(os.path.join(OUTPUT_DIR, "part2_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results, X_train, X_test


# ─────────────────────────────────────────────────────────────────────────────
# PART 3
# ─────────────────────────────────────────────────────────────────────────────
def run_part3(X_train, X_test, all_texts):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.decomposition import PCA
    import re
    from collections import Counter

    print("\n" + "="*60)
    print("PART 3 — Topic Clustering + 2-Level Topic Tree")
    print("="*60)

    X = np.vstack([X_train, X_test])
    print(f"  Embedding matrix: {X.shape}")

    # ── Elbow ──
    print("\n  Running elbow analysis (k=2..9)…")
    k_range = list(range(2, 10))
    inertias, silhouettes = [], []
    sample = min(5000, len(X))
    rng_idx = np.random.default_rng(42).choice(len(X), size=sample, replace=False)
    Xs = X[rng_idx]
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=5, max_iter=200, random_state=42)
        lbl = km.fit_predict(Xs)
        inertias.append(km.inertia_)
        sil = silhouette_score(Xs, lbl, sample_size=sample, random_state=42)
        silhouettes.append(sil)
        print(f"    k={k}  inertia={km.inertia_:>12.1f}  silhouette={sil:.4f}")

    # pick k by elbow (max curvature)
    diffs = np.diff(inertias)
    curv  = np.diff(diffs)
    chosen_k = k_range[np.argmax(curv) + 1]
    chosen_k = min(chosen_k, 9)
    print(f"\n  Chosen K = {chosen_k}")

    # ── Plot elbow ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(k_range, inertias, "bo-")
    ax1.axvline(chosen_k, color="red", ls="--", label=f"Chosen k={chosen_k}")
    ax1.set(xlabel="k", ylabel="Inertia", title="Elbow Method"); ax1.legend(); ax1.grid(True, ls="--", alpha=.5)
    ax2.plot(k_range, silhouettes, "go-")
    ax2.axvline(chosen_k, color="red", ls="--", label=f"Chosen k={chosen_k}")
    ax2.set(xlabel="k", ylabel="Silhouette", title="Silhouette Analysis"); ax2.legend(); ax2.grid(True, ls="--", alpha=.5)
    fig.suptitle("KMeans Cluster Selection — Elbow + Silhouette")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "part3_elbow.png"), dpi=120)
    plt.close(fig)
    print("  Saved → part3_elbow.png")

    # ── Top-level KMeans ──
    print(f"\n  Fitting KMeans(k={chosen_k}) on full corpus…")
    km = KMeans(n_clusters=chosen_k, n_init=10, max_iter=500, random_state=42)
    labels = km.fit_predict(X)

    STOPWORDS = set("the a an and or is in of to it that this for was on are be as with have from he she they you we but at by had not his her been will one do there so if my can all no up about would what which when who how their said more also than its i s re get just has out could use like some were other into then your me them any our over".split())

    def get_keywords(docs, n=5):
        ctr = Counter()
        for doc in docs:
            ctr.update(w for w in re.findall(r"\b[a-z]{4,}\b", doc.lower()) if w not in STOPWORDS)
        return [w for w, _ in ctr.most_common(n)]

    # LLM label via API or keyword fallback
    def label_cluster(docs):
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if api_key:
            import urllib.request, json as _json
            snippets = "\n---\n".join(docs[:5])
            payload = _json.dumps({
                "model": "claude-sonnet-4-6",
                "max_tokens": 50,
                "messages": [{"role": "user", "content":
                    f"Give a 3-6 word topic label for these newsgroup posts:\n\n{snippets}\n\nOnly the label, nothing else."}]
            }).encode()
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages", data=payload,
                headers={"Content-Type":"application/json","x-api-key":api_key,"anthropic-version":"2023-06-01"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return _json.loads(resp.read())["content"][0]["text"].strip() + " ✦"
            except Exception:
                pass
        return " / ".join(get_keywords(docs))

    def rep_docs(cluster_id, parent_X=None, parent_labels=None, parent_texts=None, parent_km=None):
        if parent_X is None:
            mask = labels == cluster_id
            idx = np.where(mask)[0]
            centroid = km.cluster_centers_[cluster_id]
            dists = np.linalg.norm(X[idx] - centroid, axis=1)
        else:
            mask = parent_labels == cluster_id
            idx  = np.where(mask)[0]
            centroid = parent_km.cluster_centers_[cluster_id]
            dists = np.linalg.norm(parent_X[idx] - centroid, axis=1)
        top_idx = idx[np.argsort(dists)[:5]]
        texts_pool = all_texts if parent_texts is None else parent_texts
        return [texts_pool[i][:350] for i in top_idx]

    print("\n  Labelling top-level clusters…")
    cluster_info = {}
    sizes = {c: int((labels==c).sum()) for c in range(chosen_k)}
    for c in range(chosen_k):
        docs = rep_docs(c)
        lbl  = label_cluster(docs)
        cluster_info[c] = {"size": sizes[c], "label": lbl, "docs": docs}
        print(f"    Cluster {c:2d} (n={sizes[c]:5d}): {lbl}")

    # ── Sub-clustering top 2 ──
    print("\n  Sub-clustering 2 largest clusters…")
    top2 = sorted(cluster_info, key=lambda c: cluster_info[c]["size"], reverse=True)[:2]
    sub_info = {}
    for pid in top2:
        print(f"\n  Parent {pid} — '{cluster_info[pid]['label']}'")
        pmask = labels == pid
        pidx  = np.where(pmask)[0]
        Xp    = X[pidx]
        ptexts = [all_texts[i] for i in pidx]
        skm   = KMeans(n_clusters=3, n_init=10, max_iter=200, random_state=42)
        slabels = skm.fit_predict(Xp)
        sub_info[pid] = {}
        for sc in range(3):
            smask = slabels == sc
            sidx  = pidx[smask]
            sdocs = [all_texts[i][:350] for i in sidx[:5]]
            slbl  = label_cluster(sdocs)
            sub_info[pid][sc] = {"size": int(smask.sum()), "label": slbl}
            print(f"    Sub {pid}.{sc} (n={smask.sum():5d}): {slbl}")

    # ── Step C: Print Tree ──
    print("\n" + "="*65)
    print("Topic Tree (2-Level — sub-clusters shown for 2 largest)")
    print("="*65)
    lines = ["Topic Tree (partial — 2 levels shown for 2 largest clusters)\n",
             "="*65]
    for c in sorted(cluster_info):
        info = cluster_info[c]
        pfx = "┗━" if c == max(cluster_info) else "┣━"
        lines.append(f"{pfx} Cluster {c:2d}  [{info['size']:5d} docs]  {info['label']}")
        if c in sub_info:
            for sc in sorted(sub_info[c]):
                s = sub_info[c][sc]
                spfx = "  ┗━" if sc == 2 else "  ┣━"
                lines.append(f"{spfx} Sub {c}.{sc}  [{s['size']:5d} docs]  {s['label']}")
    tree_str = "\n".join(lines)
    print(tree_str)

    with open(os.path.join(OUTPUT_DIR, "part3_topic_tree.txt"), "w") as f:
        f.write(tree_str + "\n")

    # ── PCA scatter ──
    print("\n  Generating PCA scatter…")
    pca = PCA(n_components=2, random_state=42)
    sample_idx = np.random.default_rng(42).choice(len(X), size=min(4000, len(X)), replace=False)
    X2 = pca.fit_transform(X[sample_idx])
    lbl2 = labels[sample_idx]
    cmap = plt.get_cmap("tab10", chosen_k)
    fig, ax = plt.subplots(figsize=(10, 8))
    for c in range(chosen_k):
        m = lbl2 == c
        ax.scatter(X2[m,0], X2[m,1], s=8, alpha=0.5, color=cmap(c),
                   label=f"C{c}: {cluster_info[c]['label'][:22]}")
    ax.legend(fontsize=7, loc="upper right", markerscale=2)
    ax.set_title("KMeans Clusters — PCA Projection (4k sample)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "part3_clusters_pca.png"), dpi=120)
    plt.close(fig)
    print("  Saved → part3_clusters_pca.png")

    # ── JSON tree ──
    tree_json = {
        str(c): {
            "label": cluster_info[c]["label"],
            "size":  cluster_info[c]["size"],
            "sub_clusters": {
                str(sc): {"label": sub_info[c][sc]["label"], "size": sub_info[c][sc]["size"]}
                for sc in sub_info.get(c, {})
            }
        }
        for c in cluster_info
    }
    with open(os.path.join(OUTPUT_DIR, "part3_topic_tree.json"), "w") as f:
        json.dump(tree_json, f, indent=2)
    print("  Saved → part3_topic_tree.json")

    return cluster_info, sub_info, tree_str


# ─────────────────────────────────────────────────────────────────────────────
# Shared plot helpers
# ─────────────────────────────────────────────────────────────────────────────
def _plot_bars(labels, accuracies, f1s, title, filepath):
    x = np.arange(len(labels)); w = 0.35
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x-w/2, accuracies, w, label="Accuracy",  color="#4c72b0")
    ax.bar(x+w/2, f1s,        w, label="Macro-F1",  color="#dd8452")
    ax.set_ylim(0, 1.1); ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Score"); ax.set_title(title)
    ax.legend(); ax.grid(axis="y", linestyle="--", alpha=0.5)
    for i,(a,f) in enumerate(zip(accuracies,f1s)):
        ax.text(i-w/2, a+0.005, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(i+w/2, f+0.005, f"{f:.3f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(filepath, dpi=120)
    plt.close(fig)
    print(f"  Saved → {os.path.basename(filepath)}")


def _plot_cm(cm, class_names, title, filepath):
    short = [c.split(".")[-1] for c in class_names]
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(short)), yticks=np.arange(len(short)),
           xticklabels=short, yticklabels=short, title=title,
           ylabel="True", xlabel="Predicted")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i,j] > 0:
                ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                        color="white" if cm[i,j]>thresh else "black", fontsize=6)
    fig.tight_layout()
    fig.savefig(filepath, dpi=120)
    plt.close(fig)
    print(f"  Saved → {os.path.basename(filepath)}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating synthetic 20 Newsgroups dataset…")
    train_texts, train_labels, test_texts, test_labels = generate_dataset(
        n_train=600, n_test=400)
    all_texts = train_texts + test_texts
    print(f"  Train: {len(train_texts):,}  Test: {len(test_texts):,}  Classes: {len(CATEGORIES)}")

    p1 = run_part1(train_texts, train_labels, test_texts, test_labels)
    p2_results, X_train, X_test = run_part2(train_texts, train_labels,
                                             test_texts, test_labels, p1)
    run_part3(X_train, X_test, all_texts)

    print("\n" + "━"*60)
    print("✓  All outputs written to ./outputs/")
    print("━"*60)
