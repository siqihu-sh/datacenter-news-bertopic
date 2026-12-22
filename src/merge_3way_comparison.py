from pathlib import Path
import textwrap
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

SCORECARD_CSV = Path("outputs/evaluation_scorecard.csv")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

STATUS_STYLE = {
    "Aligned":                  ("#1B5E20", "#E8F5E9"),
    "Accurate Abstention":      ("#0D47A1", "#E3F2FD"),
    "Corrected Human Prior":    ("#004D40", "#E0F2F1"),
    "Minor Overstatement":      ("#E65100", "#FFF3E0"),
    "Forced Coherence":         ("#BF360C", "#FBE9E7"),
    "Over-Abstraction / Drift": ("#B71C1C", "#FFEBEE"),
}

SPOTLIGHT_IDS = [1, 2, 4, 6, 11, 13]


def clean_text(val: object) -> str:
    # Convert NaN, None, or empty values cleanly to an empty string
    if pd.isna(val):
        return ""
    text = str(val).strip()
    return "" if text.lower() in {"nan", "none"} else text


def format_human_text(row: pd.Series) -> tuple[str, bool]:
    interp = clean_text(row.get("manual_interpretation"))
    note = clean_text(row.get("verification_notes"))
    if interp:
        if note:
            return f"{interp}\n[Note: {note}]", False
        return interp, False
    if note:
        return f"[Marked Uninterpretable / Scattered]\n{note}", True
    return "[Marked Uninterpretable / Scattered]", True


def wrap_lines(text: str, width: int) -> list[str]:
    lines: list[str] = []
    for para in str(text).split("\n"):
        para = para.strip()
        if not para:
            continue
        lines.extend(textwrap.wrap(para, width=width))
    return lines or [""]


def render_comparison_table(
    df: pd.DataFrame,
    out_path: Path,
    title: str,
    subtitle: str,
) -> None:
    # Use inch-based coordinates for consistent badge sizing and row height alignment
    fig_w = 18.0
    margin_x = 0.35
    col_x = [margin_x, 3.00, 6.85, 11.85]
    col_w = [2.65, 3.85, 5.00, 5.80]
    right_x = col_x[-1] + col_w[-1]

    line_h = 0.195
    header_top_h = 1.45
    col_header_h = 0.48
    footer_h = 0.30

    prepared = []
    row_heights = []

    for _, row in df.iterrows():
        human_raw, is_noise = format_human_text(row)
        ollama_raw = clean_text(row.get("ollama_interpretation"))
        gemini_raw = clean_text(row.get("gemini_interpretation"))
        audit_raw = clean_text(row.get("audit_notes"))
        short_label = clean_text(row.get("short_label")) or f"Topic #{int(row['merged_topic_id'])}"

        t_lines = wrap_lines(short_label, 24)
        h_lines = wrap_lines(human_raw, 40)
        o_lines = wrap_lines(ollama_raw, 52)
        g_lines = wrap_lines(gemini_raw, 61)
        a_lines = wrap_lines(f"Comparison: {audit_raw}", 148)

        # Compute row height from the tallest column block plus the bottom audit bar
        topic_block_h = len(t_lines) * 0.21 + 0.42
        human_block_h = 0.30 + len(h_lines) * line_h
        ollama_block_h = 0.34 + len(o_lines) * line_h
        gemini_block_h = 0.34 + len(g_lines) * line_h
        body_h = max(topic_block_h, human_block_h, ollama_block_h, gemini_block_h)
        audit_h = len(a_lines) * 0.19 + 0.16

        row_h = max(1.15, 0.14 + body_h + 0.10 + audit_h + 0.12)
        row_heights.append(row_h)
        prepared.append({
            "row": row,
            "t_lines": t_lines,
            "h_lines": h_lines,
            "o_lines": o_lines,
            "g_lines": g_lines,
            "a_lines": a_lines,
            "is_noise": is_noise,
            "audit_h": audit_h,
            "row_h": row_h,
        })

    total_h = header_top_h + col_header_h + sum(row_heights) + footer_h
    fig = plt.figure(figsize=(fig_w, total_h), dpi=200, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fig_w)
    ax.set_ylim(total_h, 0)
    ax.axis("off")

    # 1. Main title and subtitle
    ax.text(
        margin_x, 0.32, title,
        fontsize=15.5, fontweight="bold", color="#0F172A", va="top",
    )
    ax.text(
        margin_x, 0.68, subtitle,
        fontsize=9.5, color="#475569", va="top",
    )

    # 2. Horizontal legend pills for evaluation statuses
    lx = margin_x
    ly = 1.04
    for label, (fg, bg) in STATUS_STYLE.items():
        pw = len(label) * 0.072 + 0.26
        pill = mpatches.FancyBboxPatch(
            (lx, ly), pw, 0.24,
            boxstyle="round,pad=0.01,rounding_size=0.06",
            facecolor=bg, edgecolor=fg, linewidth=0.9,
        )
        ax.add_patch(pill)
        ax.text(
            lx + pw / 2, ly + 0.125, label,
            fontsize=7.8, fontweight="bold", color=fg, ha="center", va="center",
        )
        lx += pw + 0.14

    # 3. Table header bar
    y = header_top_h
    ax.add_patch(mpatches.Rectangle((margin_x, y), right_x - margin_x, col_header_h, facecolor="#1E293B"))
    headers = [
        "Topic & Corpus Share",
        "Human Benchmark (Blind Review)",
        "Local Ollama (qwen2.5:7b)",
        "Cloud Gemini (gemini-3.5-flash-lite)",
    ]
    for cx, title_txt in zip(col_x, headers):
        ax.text(
            cx + 0.12, y + col_header_h / 2, title_txt,
            fontsize=9.8, fontweight="bold", color="white", va="center",
        )
    y += col_header_h

    # 4. Render topic rows
    for idx, item in enumerate(prepared):
        row = item["row"]
        row_h = item["row_h"]
        audit_h = item["audit_h"]
        bg_row = "#FFFFFF" if idx % 2 == 0 else "#F8FAFC"

        ax.add_patch(mpatches.Rectangle((margin_x, y), right_x - margin_x, row_h, facecolor=bg_row))

        # Vertical column dividers
        for cx in col_x[1:]:
            ax.plot([cx, cx], [y, y + row_h - audit_h - 0.06], color="#E2E8F0", linewidth=0.8)

        # Col 0: Topic label, article count, and direct title share
        ax.text(
            col_x[0] + 0.12, y + 0.15,
            "\n".join(item["t_lines"]),
            fontsize=9.3, fontweight="bold", color="#0F172A", va="top", linespacing=1.32,
        )
        stats_y = y + 0.15 + len(item["t_lines"]) * 0.21 + 0.08
        ax.text(
            col_x[0] + 0.12, stats_y,
            f"n = {int(row['count'])} headlines\nDC in title: {row['dc_in_title_pct']:.1f}%",
            fontsize=8.2, color="#64748B", va="top", linespacing=1.35,
        )

        # Col 1: Human benchmark
        h_badge_txt = "Noise Reference" if item["is_noise"] else "Human Ground Truth"
        h_fg, h_bg = ("#475569", "#E2E8F0") if item["is_noise"] else ("#334155", "#F1F5F9")
        h_pw = len(h_badge_txt) * 0.068 + 0.22
        ax.add_patch(mpatches.FancyBboxPatch(
            (col_x[1] + 0.12, y + 0.13), h_pw, 0.22,
            boxstyle="round,pad=0.01,rounding_size=0.05",
            facecolor=h_bg, edgecolor=h_fg, linewidth=0.7,
        ))
        ax.text(
            col_x[1] + 0.12 + h_pw / 2, y + 0.245, h_badge_txt,
            fontsize=7.5, fontweight="bold", color=h_fg, ha="center", va="center",
        )
        ax.text(
            col_x[1] + 0.12, y + 0.43,
            "\n".join(item["h_lines"]),
            fontsize=8.8,
            style="italic" if item["is_noise"] else "normal",
            color="#475569" if item["is_noise"] else "#0F172A",
            va="top", linespacing=1.32,
        )

        # Col 2 (Ollama) & Col 3 (Gemini): Status badge and full interpretation text
        for col_i, eval_col, lines_key in [
            (2, "ollama_eval", "o_lines"),
            (3, "gemini_eval", "g_lines"),
        ]:
            status = clean_text(row.get(eval_col))
            fg, bg = STATUS_STYLE.get(status, ("#334155", "#F1F5F9"))
            pw = len(status) * 0.072 + 0.24
            bx = col_x[col_i] + 0.12
            by = y + 0.13

            ax.add_patch(mpatches.FancyBboxPatch(
                (bx, by), pw, 0.22,
                boxstyle="round,pad=0.01,rounding_size=0.05",
                facecolor=bg, edgecolor=fg, linewidth=0.9,
            ))
            ax.text(
                bx + pw / 2, by + 0.115, status,
                fontsize=7.6, fontweight="bold", color=fg, ha="center", va="center",
            )
            ax.text(
                bx, y + 0.43,
                "\n".join(item[lines_key]),
                fontsize=8.8, color="#1E293B", va="top", linespacing=1.32,
            )

        # Bottom audit takeaway bar spanning the three interpretation columns
        audit_y = y + row_h - audit_h - 0.06
        ax.add_patch(mpatches.Rectangle(
            (col_x[1] + 0.08, audit_y), right_x - col_x[1] - 0.16, audit_h,
            facecolor="#F1F5F9", edgecolor="none",
        ))
        ax.add_patch(mpatches.Rectangle(
            (col_x[1] + 0.08, audit_y), 0.05, audit_h,
            facecolor="#64748B", edgecolor="none",
        ))
        ax.text(
            col_x[1] + 0.20, audit_y + 0.08,
            "\n".join(item["a_lines"]),
            fontsize=8.2, style="italic", color="#334155", va="top", linespacing=1.28,
        )

        # Row bottom divider
        y += row_h
        ax.plot([margin_x, right_x], [y, y], color="#CBD5E1", linewidth=1.0)

    # Footer source note
    ax.text(
        margin_x, total_h - 0.12,
        "Source: Media Cloud corpus (AI AND \"data center\", Sep 12 – Dec 12, 2026; n = 4,468 articles). All evaluators read identical deduplicated evidence packets (<=50-word cap).",
        fontsize=7.8, color="#64748B", va="bottom",
    )

    plt.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path} ({fig_w:.1f} x {total_h:.1f} in)")


def main() -> None:
    df = pd.read_csv(SCORECARD_CSV).sort_values("merged_topic_id")

    # 1. Spotlight figure for 6 representative cases (best suited for README)
    spot_df = df[df["merged_topic_id"].isin(SPOTLIGHT_IDS)].copy()
    render_comparison_table(
        spot_df,
        FIG_DIR / "comparison_spotlight_6_topics.png",
        title="Side-by-Side Topic Interpretation Audit: 6 Spotlight Cases",
        subtitle="Comparing blind Human Ground Truth vs. Local Ollama (qwen2.5:7b) vs. Cloud Gemini (gemini-3.5-flash-lite) on identical evidence packets",
    )

    # 2. Complete figure covering all 14 merged topics
    render_comparison_table(
        df,
        FIG_DIR / "comparison_all_14_topics.png",
        title="Complete 14-Topic Interpretation Comparison: Human vs. Local 7B vs. Cloud LLM",
        subtitle="Full blind evaluation across all merged BERTopic clusters with per-topic audit takeaways",
    )


if __name__ == "__main__":
    main()