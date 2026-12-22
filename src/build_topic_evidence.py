import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd

MERGED_CSV = Path("outputs/titles_with_merged_topics.csv")
SUMMARY_CSV = Path("outputs/merged_topic_summary.csv")
TOPIC_INFO_CSV = Path("outputs/topic_info.csv")
LOCAL_CSV = Path("outputs/local_topic_interpretations.csv")

OUT_JSON = Path("outputs/topic_evidence.json")
OUT_MANUAL_CSV = Path("outputs/manual_interpretation_template.csv")
OUT_CARDS_TXT = Path("outputs/manual_reading_cards.txt")

MAX_REP_TITLES = 8
MAX_RANDOM_TITLES = 10


def parse_list_cell(val) -> list[str]:
    if not isinstance(val, str) or not val.strip():
        return []
    try:
        parsed = ast.literal_eval(val)
        return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        return []


def detect_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def format_card_item(prefix: str, title: str, meta: dict) -> list[str]:
    tags = []
    if meta.get("date"):
        tags.append(meta["date"])
    if meta.get("source"):
        tags.append(meta["source"])
    tag_str = f"[{' | '.join(tags)}] " if tags else ""

    lines = [f"  {prefix}. {tag_str}{title}"]
    if meta.get("url"):
        lines.append(f"      URL: {meta['url']}")
    return lines


def main() -> None:
    df = pd.read_csv(MERGED_CSV)
    df = df[df["merged_topic_id"] != -1].copy()
    df["title_clean"] = df["title_clean"].fillna("").astype(str)

    url_col = detect_col(df, ["url", "article_url", "link"])
    date_col = detect_col(df, ["publish_date", "date", "published_at"])
    source_col = detect_col(df, ["media_name", "source", "domain"])

    # Build lookup from clean title -> metadata for human verification cards only
    meta_lookup: dict[str, dict] = {}
    for _, row in df.iterrows():
        t = row["title_clean"]
        if t and t not in meta_lookup:
            raw_date = str(row[date_col]).strip()[:10] if date_col and pd.notna(row[date_col]) else ""
            raw_src = str(row[source_col]).strip() if source_col and pd.notna(row[source_col]) else ""
            raw_url = str(row[url_col]).strip() if url_col and pd.notna(row[url_col]) else ""
            meta_lookup[t] = {"date": raw_date, "source": raw_src, "url": raw_url}

    summary = pd.read_csv(SUMMARY_CSV)
    summary = summary[summary["merged_topic_id"] != -1].copy()

    topic_info = pd.read_csv(TOPIC_INFO_CSV)
    local_df = pd.read_csv(LOCAL_CSV).set_index("merged_topic_id")

    rep_by_old = {
        int(row["Topic"]): parse_list_cell(row.get("Representative_Docs", ""))
        for _, row in topic_info.iterrows()
    }

    evidence_list = []
    manual_rows = []
    card_lines = []

    for _, srow in summary.iterrows():
        mid = int(srow["merged_topic_id"])
        old_ids = [int(x.strip()) for x in str(srow["old_topic_ids"]).split(",")]
        count = int(srow["count"])
        dc_pct = float(srow["dc_in_title_pct"])

        kw = str(local_df.loc[mid, "local_ctfidf_keywords"])
        phr = str(local_df.loc[mid, "local_ctfidf_phrases"])

        # 1. Round-robin representative headlines across merged old topics
        rep_titles, seen = [], set()
        max_len = max((len(rep_by_old.get(oid, [])) for oid in old_ids), default=0)
        for i in range(max_len):
            for oid in old_ids:
                docs_list = rep_by_old.get(oid, [])
                if i < len(docs_list):
                    t = docs_list[i]
                    if t not in seen:
                        seen.add(t)
                        rep_titles.append(t)
                    if len(rep_titles) >= MAX_REP_TITLES:
                        break
            if len(rep_titles) >= MAX_REP_TITLES:
                break

        # 2. Stratified random headlines (excluding representative docs)
        sub = df[df["merged_topic_id"] == mid]
        pool = sub[~sub["title_clean"].isin(seen)].drop_duplicates(subset=["title_clean"])
        rng = np.random.default_rng(42 + mid)

        per_old = {}
        for oid in old_ids:
            titles = pool[pool["topic"] == oid]["title_clean"].tolist()
            if titles:
                rng.shuffle(titles)
                per_old[oid] = titles

        rand_titles = []
        idx = 0
        while len(rand_titles) < MAX_RANDOM_TITLES:
            added = False
            for oid in old_ids:
                lst = per_old.get(oid, [])
                if idx < len(lst):
                    rand_titles.append(lst[idx])
                    added = True
                    if len(rand_titles) >= MAX_RANDOM_TITLES:
                        break
            if not added:
                break
            idx += 1

        # JSON for LLMs: titles only (no URLs or external metadata)
        evidence_list.append({
            "merged_topic_id": mid,
            "old_topic_ids": old_ids,
            "count": count,
            "dc_in_title_pct": dc_pct,
            "local_ctfidf_keywords": kw,
            "local_ctfidf_phrases": phr,
            "representative_titles": rep_titles,
            "random_titles": rand_titles,
        })

        manual_rows.append({
            "merged_topic_id": mid,
            "count": count,
            "local_ctfidf_keywords": kw,
            "local_ctfidf_phrases": phr,
            "manual_short_label": "",
            "manual_key_phrases": "",
            "manual_interpretation": "",
            "verification_notes": "",
        })

        card_lines.append("=" * 76)
        card_lines.append(
            f"TOPIC #{mid} | n={count} | old_topics={old_ids} | dc_in_title={dc_pct}%"
        )
        card_lines.append(f"c-TF-IDF Keywords: {kw}")
        card_lines.append(f"c-TF-IDF Phrases : {phr}")
        card_lines.append("\n[Representative Headlines]")
        for i, t in enumerate(rep_titles, 1):
            card_lines.extend(format_card_item(f"R{i}", t, meta_lookup.get(t, {})))
        card_lines.append("\n[Random Sample Headlines]")
        for i, t in enumerate(rand_titles, 1):
            card_lines.extend(format_card_item(f"S{i}", t, meta_lookup.get(t, {})))
        card_lines.append("")

    OUT_JSON.write_text(json.dumps(evidence_list, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(manual_rows).to_csv(OUT_MANUAL_CSV, index=False)
    OUT_CARDS_TXT.write_text("\n".join(card_lines), encoding="utf-8")

    print(f"Detected metadata columns -> url: {url_col}, date: {date_col}, source: {source_col}")
    print(f"Saved unified evidence JSON (titles only): {OUT_JSON}")
    print(f"Saved manual reading cards (with URLs)   : {OUT_CARDS_TXT}")
    print(f"Saved manual CSV template                : {OUT_MANUAL_CSV}")


if __name__ == "__main__":
    main()
