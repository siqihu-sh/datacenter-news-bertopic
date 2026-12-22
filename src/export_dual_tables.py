from pathlib import Path
import pandas as pd

ARTICLES_CSV = Path("outputs/titles_with_merged_topics.csv")
COMPARISON_CSV = Path("outputs/topic_comparison_3way.csv")
TOPIC_INFO_CSV = Path("outputs/topic_info.csv")

LOCAL_OUT = Path("outputs/local_full_dataset.csv")
PUBLIC_OUT = Path("outputs/public_topic_assignments.csv")
PUBLIC_INFO_OUT = Path("outputs/topic_info_public.csv")

PUBLIC_COLS = [
    "id",
    "publish_date",
    "language",
    "media_name",
    "topic_raw",
    "topic",
    "assignment_stage",
    "merged_topic_id",
    "title_has_dc",
]


def main() -> None:
    articles = pd.read_csv(ARTICLES_CSV)
    comparison = pd.read_csv(COMPARISON_CSV)

    # 1. Local full dataset: retain all columns and merge 3-way topic interpretations (outliers -1 remain blank)
    comp_cols = [
        c for c in [
            "merged_topic_id",
            "local_ctfidf_phrases",
            "manual_interpretation",
            "ollama_interpretation",
            "gemini_interpretation",
        ]
        if c in comparison.columns
    ]
    local_full = articles.merge(comparison[comp_cols], on="merged_topic_id", how="left")
    local_full.to_csv(LOCAL_OUT, index=False)

    # 2. Public dehydrated dataset: keep only non-copyrighted IDs, metadata, and topic assignments
    public_df = articles[[c for c in PUBLIC_COLS if c in articles.columns]].copy()
    public_df.to_csv(PUBLIC_OUT, index=False)

    # 3. Export public topic metadata with Representative_Docs stripped if topic_info.csv exists
    if TOPIC_INFO_CSV.exists():
        info = pd.read_csv(TOPIC_INFO_CSV)
        info.drop(columns=["Representative_Docs"], errors="ignore").to_csv(
            PUBLIC_INFO_OUT, index=False
        )
        print(f"Saved public topic info : {PUBLIC_INFO_OUT}")

    dates = public_df["publish_date"].dropna()
    print(f"Saved local full table  : {LOCAL_OUT} ({len(local_full)} rows, {len(local_full.columns)} cols)")
    print(f"Saved public table      : {PUBLIC_OUT} ({len(public_df)} rows, {len(public_df.columns)} cols)")
    print("Public columns          :", list(public_df.columns))
    print(f"Date range              : {dates.min()} to {dates.max()} | Outlets: {public_df['media_name'].nunique()}")


if __name__ == "__main__":
    main()