import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

MERGED_CSV = "outputs/titles_with_merged_topics.csv"
OUT_CSV = "outputs/local_topic_interpretations.csv"

DOMAIN_STOP_WORDS = list(
    ENGLISH_STOP_WORDS.union({"data", "center", "centers", "ai"})
)


def ctfidf_terms(docs, ngram_range, top_n, min_count=2, dedup=False):
    # Native BERTopic c-TF-IDF: tf * log(1 + avg_words_per_class / cf)
    vec = CountVectorizer(
        stop_words=DOMAIN_STOP_WORDS,
        ngram_range=ngram_range,
        min_df=1,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9-]+\b",
    )
    X = vec.fit_transform(docs).toarray().astype(float)
    terms = vec.get_feature_names_out()

    tf = X / np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    avg_words = X.sum() / X.shape[0]
    cf = X.sum(axis=0)
    scores = tf * np.log(1.0 + avg_words / np.maximum(cf, 1.0))

    results = []
    for row_scores, row_counts in zip(scores, X):
        picked = []
        for idx in np.argsort(-row_scores):
            if row_scores[idx] <= 0 or row_counts[idx] < min_count:
                continue
            term = terms[idx]
            if dedup and any(term in p or p in term for p in picked):
                continue
            picked.append(term)
            if len(picked) >= top_n:
                break
        results.append(" | ".join(picked))
    return results


def main() -> None:
    df = pd.read_csv(MERGED_CSV)
    df = df[df["merged_topic_id"] != -1].copy()
    df["title_clean"] = df["title_clean"].fillna("").astype(str)

    topic_ids = sorted(df["merged_topic_id"].unique().astype(int))
    docs, counts = [], []
    for tid in topic_ids:
        sub = df[df["merged_topic_id"] == tid]
        docs.append(" ".join(sub["title_clean"].tolist()))
        counts.append(len(sub))

    out_df = pd.DataFrame({
        "merged_topic_id": topic_ids,
        "count": counts,
        "local_ctfidf_keywords": ctfidf_terms(
            docs, ngram_range=(1, 1), top_n=10, min_count=2
        ),
        "local_ctfidf_phrases": ctfidf_terms(
            docs, ngram_range=(2, 3), top_n=6, min_count=2, dedup=True
        ),
    })

    out_df.to_csv(OUT_CSV, index=False)

    for _, r in out_df.iterrows():
        print(f"=== Topic #{int(r['merged_topic_id']):>2} (n={int(r['count'])}) ===")
        print(f"  Keywords: {r['local_ctfidf_keywords']}")
        print(f"  Phrases : {r['local_ctfidf_phrases']}\n")

    print(f"Saved to {OUT_CSV}")


if __name__ == "__main__":
    main()
