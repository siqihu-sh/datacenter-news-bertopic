from pathlib import Path
import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from umap import UMAP

DATA_PATH = Path("data/processed/cleaned_titles.parquet")
EMB_PATH = Path("data/processed/title_embeddings.npy")
OUT_DIR = Path("outputs")

# Exclude search-query words from topic keyword labels so real subtopics stand out
DOMAIN_STOP_WORDS = list(
    ENGLISH_STOP_WORDS.union({"data", "center", "centers", "ai"})
)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

    df = pd.read_parquet(DATA_PATH)
    docs = df["title_clean"].tolist()

    # Step 1: Load cached sentence embeddings (or compute if missing)
    emb_model = SentenceTransformer("all-MiniLM-L6-v2")
    if EMB_PATH.exists():
        embeddings = np.load(EMB_PATH)
        print(f"Loaded cached embeddings from: {EMB_PATH}")
    else:
        embeddings = emb_model.encode(
            docs,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.save(EMB_PATH, embeddings)
        print(f"Saved embeddings to: {EMB_PATH}")

    # Step 2: Baseline UMAP + HDBSCAN grouping (keeps the 27 clean core topics intact)
    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=30,
        min_samples=10,
        metric="euclidean",
        prediction_data=True,
    )

    # Step 3: Clean keyword extraction
    vectorizer_model = CountVectorizer(
        stop_words=DOMAIN_STOP_WORDS,
        ngram_range=(1, 2),
        min_df=2,
    )
    representation_model = {
        "KeyBERT": KeyBERTInspired(),
        "MMR": MaximalMarginalRelevance(diversity=0.4),
    }

    topic_model = BERTopic(
        embedding_model=emb_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
        calculate_probabilities=False,
        verbose=False,
    )

    topics_raw, _ = topic_model.fit_transform(docs, embeddings=embeddings)

    # Step 4: 3-round outlier relay (precision-first order)
    # Round 1: exact keyword match
    topics_r1 = topic_model.reduce_outliers(
        docs, topics_raw, strategy="c-tf-idf", threshold=0.20
    )
    # Round 2: whole-headline semantic similarity
    topics_r2 = topic_model.reduce_outliers(
        docs, topics_r1, strategy="embeddings", embeddings=embeddings, threshold=0.45
    )
    # Round 3: tighter phrase-distribution match for mixed/borderline headlines
    topics_r3 = topic_model.reduce_outliers(
        docs,
        topics_r2,
        strategy="distributions",
        threshold=0.18,
        distributions_params={"window": 3, "stride": 1},
    )

    topic_model.update_topics(
        docs,
        topics=topics_r3,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
    )

    # Track how each row got its topic for full transparency
    stages = []
    for t0, t1, t2, t3 in zip(topics_raw, topics_r1, topics_r2, topics_r3):
        if t0 != -1:
            stages.append("original_hdbscan")
        elif t1 != -1:
            stages.append("rescued_ctfidf")
        elif t2 != -1:
            stages.append("rescued_embeddings")
        elif t3 != -1:
            stages.append("rescued_distributions")
        else:
            stages.append("remaining_outlier")

    df["topic_raw"] = topics_raw
    df["topic"] = topics_r3
    df["assignment_stage"] = stages

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(OUT_DIR / "topic_info.csv", index=False)
    df.to_csv(OUT_DIR / "titles_with_topics.csv", index=False)

    n0 = sum(t == -1 for t in topics_raw)
    n1 = sum(t == -1 for t in topics_r1)
    n2 = sum(t == -1 for t in topics_r2)
    n3 = sum(t == -1 for t in topics_r3)
    print("\n=== Outlier Reduction Relay Summary ===")
    print(f"Baseline -1:                 {n0:>4} ({n0/len(docs)*100:.1f}%)")
    print(f"After R1 (c-tf-idf >= 0.20): {n1:>4} (rescued {n0 - n1:>3})")
    print(f"After R2 (embed    >= 0.45): {n2:>4} (rescued {n1 - n2:>3})")
    print(f"After R3 (distrib  >= 0.18): {n3:>4} (rescued {n2 - n3:>3})")
    print(f"Total rescued: {n0 - n3} | Remaining -1: {n3} ({n3/len(docs)*100:.1f}%)")

    print("\n=== Spot-Check Your Two Missed Articles ===")
    for label, prefix in [("Huang transcript", "7a04d616ad9"), ("Hawley moratorium", "633c09d62e")]:
        hit = df[df["id"].astype(str).str.startswith(prefix)]
        if not hit.empty:
            r = hit.iloc[0]
            print(f"  - {label:<18} | {r['assignment_stage']:<22} | {r['topic_raw']} -> {r['topic']}")


if __name__ == "__main__":
    main()
