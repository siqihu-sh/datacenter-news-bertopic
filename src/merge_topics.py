from pathlib import Path
import pandas as pd

INPUT_PATH = Path("outputs/titles_with_topics.csv")
OUT_DOCS_PATH = Path("outputs/titles_with_merged_topics.csv")
OUT_SUMMARY_PATH = Path("outputs/merged_topic_summary.csv")

# Pure grouping map: (merged_topic_id, list_of_old_topic_ids)
# No pre-assigned labels or tiers so all three interpretation tracks remain independent
MERGE_PLAN = [
    (1, [0, 3, 26]),
    (2, [4, 9, 14, 17, 21]),
    (3, [2, 22]),
    (4, [1]),
    (5, [8, 10, 12, 19, 20]),
    (6, [5]),
    (7, [6]),
    (8, [7]),
    (9, [18, 24]),
    (10, [11]),
    (11, [23, 25]),
    (12, [13]),
    (13, [15]),
    (14, [16]),
]

DC_TITLE_PATTERN = r"\bdata[\s-]?centers?\b|\bhyperscale\b|\bcolocation\b"


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Topic assignment file not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    id_map = {-1: -1}
    old_ids_by_merged = {-1: "-1"}
    for new_id, old_ids in MERGE_PLAN:
        old_ids_by_merged[new_id] = ", ".join(str(x) for x in old_ids)
        for old_id in old_ids:
            id_map[old_id] = new_id

    unmapped = sorted(set(df["topic"].unique()) - set(id_map.keys()))
    if unmapped:
        print(f"Warning: unmapped topic IDs kept as -1: {unmapped}")

    df["merged_topic_id"] = df["topic"].map(id_map).fillna(-1).astype(int)
    df["title_has_dc"] = df["title_clean"].str.contains(
        DC_TITLE_PATTERN, case=False, regex=True, na=False
    )

    assigned_total = int((df["merged_topic_id"] != -1).sum())

    summary = (
        df.groupby("merged_topic_id", as_index=False)
        .agg(count=("title_clean", "size"), dc_in_title=("title_has_dc", "sum"))
    )
    summary["old_topic_ids"] = summary["merged_topic_id"].map(old_ids_by_merged)
    summary["pct_all"] = (summary["count"] / len(df) * 100).round(2)
    summary["pct_assigned"] = summary.apply(
        lambda r: round(r["count"] / assigned_total * 100, 2)
        if r["merged_topic_id"] != -1
        else 0.0,
        axis=1,
    )
    summary["dc_in_title_pct"] = (
        summary["dc_in_title"] / summary["count"] * 100
    ).round(1)

    # Sort 1..14 first, keep -1 (outliers) at the bottom
    summary["sort_key"] = summary["merged_topic_id"].apply(lambda x: 999 if x == -1 else x)
    summary = (
        summary.sort_values("sort_key")
        .drop(columns=["sort_key"])
        .reset_index(drop=True)
    )

    cols = [
        "merged_topic_id", "old_topic_ids", "count",
        "pct_all", "pct_assigned", "dc_in_title", "dc_in_title_pct",
    ]
    summary = summary[cols]

    df.to_csv(OUT_DOCS_PATH, index=False)
    summary.to_csv(OUT_SUMMARY_PATH, index=False)

    print(f"Saved merged article table to: {OUT_DOCS_PATH}")
    print(f"Saved 14-topic summary to:    {OUT_SUMMARY_PATH}\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
