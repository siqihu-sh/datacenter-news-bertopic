from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

COMP_CSV = Path("outputs/topic_comparison_3way.csv")
PUB_CSV = Path("outputs/public_topic_assignments.csv")
SCORECARD_OUT = Path("outputs/evaluation_scorecard.csv")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

SHORT_LABELS = {
    1: "T1: Local Bans vs. Big Tech Push",
    2: "T2: Nvidia CEO Spy Scandal",
    3: "T3: 2026 Midterms & Energy Bills",
    4: "T4: Scattered AI & Politics (Noise)",
    5: "T5: AI & Tech Stock Sell-off",
    6: "T6: SpaceX Orbital Data Centers",
    7: "T7: Anthropic Trillion-Dollar IPO",
    8: "T8: Intel Drop & Memory Costs",
    9: "T9: Fed Rate Hikes & Jobs",
    10: "T10: AI Debt & Energy Concerns",
    11: "T11: Google Space DC & Capex",
    12: "T12: Power Grid Modernization",
    13: "T13: Scattered OpenAI News (Noise)",
    14: "T14: Alibaba Chips & Export Race",
}

EVAL_ROWS = [
    (1,  "Aligned",               "Aligned",                   "Both capture local moratoria and big tech push"),
    (2,  "Aligned",               "Aligned",                   "Gemini extracts finer headline details (suit, subsidiaries)"),
    (3,  "Aligned",               "Aligned",                   "Both capture mixed midterm and energy-bill coverage"),
    (4,  "Forced Coherence",      "Accurate Abstention",       "Noise cluster: local 7B fabricates narrative; Gemini abstains"),
    (5,  "Aligned",               "Aligned",                   "Core AI/tech sell-off aligned across all three"),
    (6,  "Corrected Human Prior", "Corrected Human Prior",     "Both models anchor to FCC orbital satellites vs. human 'Mars' prior"),
    (7,  "Aligned",               "Minor Overstatement",       "Gemini upgrades $1.4T-$2T valuation range to 'multi-trillion-dollar'"),
    (8,  "Aligned",               "Aligned",                   "Both capture Intel drop and surging RAM/memory costs"),
    (9,  "Aligned",               "Aligned",                   "Macroeconomic rate hike and jobs focus aligned"),
    (10, "Aligned",               "Aligned",                   "Both surfaced debt/CoreWeave theme verified on manual review"),
    (11, "Aligned",               "Over-Abstraction / Drift",  "Gemini drops 'space DC' and generalizes 1 Finland probe to 3 firms"),
    (12, "Aligned",               "Aligned",                   "Grid upgrades and alternative energy sources aligned"),
    (13, "Forced Coherence",      "Accurate Abstention",       "Noise cluster: local 7B forces narrative; Gemini abstains"),
    (14, "Aligned",               "Aligned",                   "Alibaba AI chip and US-China export controls aligned"),
]


def build_scorecard(comp_df: pd.DataFrame) -> pd.DataFrame:
    eval_df = pd.DataFrame(
        EVAL_ROWS,
        columns=["merged_topic_id", "ollama_eval", "gemini_eval", "audit_notes"],
    )
    merged = comp_df.merge(eval_df, on="merged_topic_id", how="left")
    merged["short_label"] = merged["merged_topic_id"].map(SHORT_LABELS)
    for col in ["manual_interpretation", "ollama_interpretation", "gemini_interpretation"]:
        merged[f"{col.split('_')[0]}_words"] = merged[col].fillna("").apply(lambda s: len(str(s).split()))
    merged.to_csv(SCORECARD_OUT, index=False)
    return merged


def plot_topic_distribution(df: pd.DataFrame) -> None:
    d = df.sort_values("count", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=200)

    cmap = plt.cm.YlGnBu
    norm = plt.Normalize(vmin=0, vmax=100)
    colors = [cmap(0.2 + 0.75 * norm(v)) for v in d["dc_in_title_pct"]]

    bars = ax.barh(d["short_label"], d["count"], color=colors, edgecolor="#333333", linewidth=0.5)
    for bar, (_, row) in zip(bars, d.iterrows()):
        w = bar.get_width()
        ax.text(
            w + 15,
            bar.get_y() + bar.get_height() / 2,
            f"n={int(row['count'])}  (DC in title: {row['dc_in_title_pct']:.1f}%)",
            va="center",
            fontsize=8.5,
            color="#222222",
        )

    ax.set_xlim(0, d["count"].max() * 1.38)
    ax.set_xlabel("Number of News Headlines", fontsize=10, fontweight="bold")
    ax.set_title(
        "14 Merged Topics by Volume & Direct 'Data Center' Title Share\n(Media Cloud Corpus: Sep 12 – Dec 12, 2026 | n = 4,138 clustered)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "topic_distribution_dc_share.png", dpi=200)
    plt.close()


def plot_evaluation_matrix(df: pd.DataFrame) -> None:
    d = df.sort_values("merged_topic_id", ascending=True).copy()
    status_colors = {
        "Aligned": "#4CAF50",
        "Accurate Abstention": "#2196F3",
        "Corrected Human Prior": "#009688",
        "Minor Overstatement": "#FFB300",
        "Forced Coherence": "#F4511E",
        "Over-Abstraction / Drift": "#C62828",
    }

    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=200)
    y_positions = np.arange(len(d))[::-1]
    cols = [("ollama_eval", "Local Ollama\n(qwen2.5:7b)"), ("gemini_eval", "Cloud Gemini\n(gemini-3.5-flash-lite)")]

    for col_idx, (col_name, _) in enumerate(cols):
        for y, (_, row) in zip(y_positions, d.iterrows()):
            status = row[col_name]
            rect = mpatches.FancyBboxPatch(
                (col_idx + 0.06, y - 0.36),
                0.88,
                0.72,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=status_colors.get(status, "#BDBDBD"),
                edgecolor="white",
                linewidth=1.2,
            )
            ax.add_patch(rect)
            ax.text(
                col_idx + 0.5,
                y,
                status,
                ha="center",
                va="center",
                color="white",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xlim(0, 2)
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels([c[1] for c in cols], fontsize=10, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(y_positions)
    ax.set_yticklabels(d["short_label"], fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

    ax.set_title(
        "Blind Topic Interpretation Audit: Local 7B vs. Cloud LLM (vs. Human Benchmark)",
        fontsize=11.5,
        fontweight="bold",
        pad=28,
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_evaluation_matrix.png", dpi=200)
    plt.close()


def plot_weekly_trends(pub_df: pd.DataFrame) -> None:
    d = pub_df.copy()
    d["dt"] = pd.to_datetime(d["publish_date"], errors="coerce")
    d = d.dropna(subset=["dt"])
    d = d[d["merged_topic_id"].isin([1, 2, 3, 5, 6, 11])].copy()
    d["week"] = d["dt"].dt.to_period("W").apply(lambda p: p.start_time)

    pivot = d.pivot_table(index="week", columns="merged_topic_id", values="id", aggfunc="count", fill_value=0)

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=200)
    for tid in [1, 5, 2, 3, 11, 6]:
        if tid in pivot.columns:
            ax.plot(pivot.index, pivot[tid], marker="o", linewidth=2, markersize=4, label=SHORT_LABELS[tid])

    ax.set_xlabel("Week Starting (2026)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Weekly Headline Count", fontsize=10, fontweight="bold")
    ax.set_title("Weekly Volume of Selected Data Center & AI News Topics (Sep–Dec 2026)", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "topic_trends_weekly.png", dpi=200)
    plt.close()


def main() -> None:
    comp_df = pd.read_csv(COMP_CSV)
    pub_df = pd.read_csv(PUB_CSV)

    scorecard = build_scorecard(comp_df)
    plot_topic_distribution(scorecard)
    plot_evaluation_matrix(scorecard)
    plot_weekly_trends(pub_df)

    print("Saved:", SCORECARD_OUT)
    for col in ["manual_words", "ollama_words", "gemini_words"]:
        print(f"  {col:14s} -> avg={scorecard[col].mean():.1f}, max={scorecard[col].max()}")
    print("Saved 3 charts to figures/")


if __name__ == "__main__":
    main()