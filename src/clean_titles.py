from pathlib import Path
import re
import ftfy
import pandas as pd

RAW_PATH = Path("data/raw/media_cloud_titles.csv")
OUT_PATH = Path("data/processed/cleaned_titles.parquet")
EMB_PATH = Path("data/processed/title_embeddings.npy")

BOILERPLATE_PATTERN = re.compile(r"^ap top\b.*\bnews at\b", re.IGNORECASE)


def clean_title_text(val: object) -> str:
    """Fix encoding issues and normalize whitespace."""
    if pd.isna(val):
        return ""
    text = ftfy.fix_text(str(val))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_url(val: object) -> str:
    """Remove tracking parameters and trailing slashes from URLs."""
    if pd.isna(val):
        return ""
    url = str(val).strip()
    url = re.split(r"[?#]", url, maxsplit=1)[0]
    return url.rstrip("/").lower()


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)
    initial_rows = len(df)

    # Keep English rows only
    if "language" in df.columns:
        df = df[df["language"].fillna("").str.lower().isin(["en", "eng", "english"])].copy()

    # Clean title text and drop ultra-short rows
    df["title_raw"] = df["title"]
    df["title_clean"] = df["title_raw"].map(clean_title_text)
    df = df[df["title_clean"].str.len() >= 5].copy()

    # Remove AP hourly news digest roundups
    is_digest = df["title_clean"].str.contains(BOILERPLATE_PATTERN, na=False)
    removed_digests = int(is_digest.sum())
    df = df[~is_digest].copy()

    # Normalize URL and publication date
    df["url_clean"] = df["url"].map(normalize_url) if "url" in df.columns else ""
    if "publish_date" in df.columns:
        df["publish_dt"] = pd.to_datetime(df["publish_date"], errors="coerce")

    # Deduplicate by title (ignoring uppercase/lowercase differences)
    df["_title_key"] = df["title_clean"].str.lower()
    df = df.drop_duplicates(subset=["_title_key"]).drop(columns=["_title_key"]).copy()

    # Deduplicate by URL when URL is present
    has_url = df["url_clean"] != ""
    df_with_url = df[has_url].drop_duplicates(subset=["url_clean"])
    df_no_url = df[~has_url]
    df = pd.concat([df_with_url, df_no_url], ignore_index=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)

    # Delete old embeddings cache so it recalculates on the updated row count
    if EMB_PATH.exists():
        EMB_PATH.unlink()

    print(f"Initial rows: {initial_rows}")
    print(f"Removed wire digests: {removed_digests}")
    print(f"Cleaned rows: {len(df)}")


if __name__ == "__main__":
    main()
