# Auditing LLM Topic Interpretation: Local 7B vs. Cloud LLM on AI Data Center News

A reproducible BERTopic and topic-interpretation evaluation pipeline analyzing **4,468 cleaned news headlines** (filtered from 5,356 raw Media Cloud records) across **136 online outlets** (September 12 – December 12, 2026). Rather than accepting automated LLM topic labels at face value, this project benchmarks a **local open-source 7B model** (`qwen2.5:7b` via Ollama) and a **cloud LLM** (`gemini-3.5-flash-lite`) against a **blind human ground truth** using identical, deduplicated evidence packets.

---

## Key Findings

![Topic Distribution and Data Center Title Share](figures/topic_distribution_dc_share.png)

1. **Topic Spillover Beyond Physical Infrastructure:** Although all 4,468 cleaned articles (filtered from 5,356 raw records) originated from a full-text Media Cloud query for `AI AND "data center"`, direct headline mentions of data centers concentrate heavily by volume in **Topic #1** (*Local Bans vs. Big Tech Push*, `n=1,020`, `94.7%` title mention). Much of the remaining coverage spills into chip geopolitics, AI stock volatility, corporate IPOs, and macroeconomics.
2. **Forced Coherence in Local 7B Models (Hallucination Risk):** On the two noisy, scattered clusters that human review marked as uninterpretable (**Topics #4 and #13**), cloud Gemini accurately abstained (`2/2`), whereas local `qwen2.5:7b` fabricated plausible-sounding narratives (`0/2`) by stitching together high-frequency entities.
3. **Subtle Over-Abstraction & Attribution Drift in Cloud LLMs:** Fact-checking sampled headlines confirmed **zero parametric memory leakage** on high-detail clusters (Topics #2 and #7). However, on mixed **Topic #11**, Gemini smoothed away the primary *"Google space-based data centers"* thread and generalized a single Finland forest-clearing investigation into multi-company *"legal investigations."* On **Topic #7**, it mildly overstated a `$1.4T–$2T` IPO valuation range as *"multi-trillion-dollar."*
4. **Cross-Validation Value for Human Analysts:** On **Topic #6**, both models strictly anchored to FCC filings for SpaceX's orbital satellite data centers—catching a human prior bias that initially misread the cluster as *"data centers on Mars."*

![Side-by-Side Spotlight Comparison](figures/comparison_spotlight_6_topics.png)

> *See the complete 14-topic side-by-side visual in [`figures/comparison_all_14_topics.png`](figures/comparison_all_14_topics.png), the compact status matrix in [`figures/model_evaluation_matrix.png`](figures/model_evaluation_matrix.png), or the structured CSV in [`outputs/evaluation_scorecard.csv`](outputs/evaluation_scorecard.csv).*

![Weekly Topic Volume](figures/topic_trends_weekly.png)

---

## Methodology & Pipeline

1. **Data Preprocessing & Deduplication (`src/clean_titles.py`):**
   - **Corpus Funnel:** Started with **5,356 raw Media Cloud records** and removed **888 entries (16.6%)** through filtering and deduplication, yielding a final clean corpus of **4,468 articles** across **136 outlets** stored in Parquet format (`cleaned_titles.parquet`).
   - **Language & Length Filtering:** Filtered raw exports to English-language articles (`en`, `eng`, `english`), normalized raw headline text, and dropped ultra-short or malformed titles (fewer than 5 characters).
   - **Wire-Digest Filtering:** Removed recurring AP hourly news digest roundups via regex (`BOILERPLATE_PATTERN`) so multi-topic wire summaries would not distort cluster coherence.
   - **Normalization & Two-Stage Deduplication:** Normalized article URLs and parsed publication timestamps, then deduplicated first by case-insensitive cleaned headline and second by normalized URL.
   - **Embedding Cache Integrity:** Automatically invalidates any existing precomputed embedding cache (`title_embeddings.npy`) whenever preprocessing reruns, ensuring downstream embeddings always match the exact cleaned row index.
2. **Topic Modeling, Outlier Reduction & Merging (`src/run_bertopic.py`, `src/merge_topics.py`):** Headlines were modeled with BERTopic into **27 baseline topics**, refined through a **3-round outlier reduction** (`c-TF-IDF`, `embeddings`, and `distributions`), and manually merged into **14 thematic clusters** (`4,138` assigned articles; `330` remaining outliers, `7.4%`). A direct-mention flag (`title_has_dc`) was also computed to quantify *topic spillover* versus headlines explicitly referencing data centers.
3. **Standardized Blind Evidence Packets (`src/build_topic_evidence.py`):** To prevent near-duplicate syndicated coverage from dominating prompts, each cluster was sampled into up to **8 representative + 10 random headlines** deduplicated at `cosine similarity >= 0.85`, paired with local `c-TF-IDF` key phrases.
4. **Three-Way Controlled Evaluation (`src/interpret_topics_*.py`, `src/merge_3way_comparison.py`):**
   - **Human Benchmark:** Blind manual reading of evidence cards prior to inspecting model outputs (with transparent verification notes for post-audit updates).
   - **Local Model (`qwen2.5:7b` via Ollama):** Zero-cost, privacy-preserving local inference (`temperature=0.1`, JSON mode).
   - **Cloud Model (`gemini-3.5-flash-lite`):** Structured Pydantic schema output under the exact same prompt and 50-word interpretation cap.

| Evaluator | Model / Mode | Avg / Max Length | Noise Abstention (#4, #13) | Primary Strength | Primary Failure Mode |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Human** | Blind manual review | 9.1 / 28 words | Reference (2/2) | Preserves true thematic weights | Susceptible to prior-knowledge bias (#6) |
| **Local LLM** | Ollama `qwen2.5:7b` | 21.2 / 30 words | 0 / 2 | Local privacy; stays concrete (#11) | Forced coherence on noise clusters (#4, #13) |
| **Cloud LLM** | `gemini-3.5-flash-lite` | 31.8 / 44 words | 2 / 2 | Reliable noise abstention; high detail (#2) | Over-abstraction & attribution drift (#11) |

---

## Data Acquisition & Copyright Compliance

### Data Source & Search Query
The headline corpus was collected from **Media Cloud** using its online news search interface with the following Boolean query:

```text
AI AND "data center"
```

- **Date Range:** September 12, 2026 – December 12, 2026
- **Corpus Size:** 5,356 raw records retrieved; 4,468 cleaned articles across 136 online news outlets after filtering and deduplication
- **Media Cloud Collection:** `[Update to your exact Media Cloud collection]`

### Dehydrated Dataset Policy
To respect publisher copyright and news licensing terms, **raw news headlines, article URLs, reading cards, and BERTopic representative document columns are excluded from this public repository**.

This repository follows a standard **dehydrated dataset** release practice:
- **Publicly Shared (`outputs/`):**
  - `public_topic_assignments.csv`: Media Cloud story `id`, `publish_date`, `language`, `media_name`, and topic assignment columns (all headline and URL fields stripped).
  - `topic_info_public.csv`: BERTopic cluster metadata with `Representative_Docs` removed.
  - `topic_comparison_3way.csv`, `evaluation_scorecard.csv`, and individual interpretation CSVs: Aggregate three-way topic interpretations, `c-TF-IDF` phrases, and audit ratings.
- **Kept Local Only (`.gitignore`):** `data/`, `outputs/local_full_dataset.csv`, `outputs/titles_with_merged_topics.csv`, `outputs/titles_with_topics.csv`, `outputs/topic_info.csv`, `outputs/topic_evidence.json`, and `outputs/manual_reading_cards.txt`.

Researchers wishing to reproduce the full pipeline can re-query Media Cloud with the Boolean expression and date range above, match records by story `id`, and run the scripts in `src/`.

---

## Repository Structure

```text
datacenter-news-bertopic/
├── figures/
│   ├── topic_distribution_dc_share.png
│   ├── comparison_spotlight_6_topics.png
│   ├── comparison_all_14_topics.png
│   ├── model_evaluation_matrix.png
│   └── topic_trends_weekly.png
├── outputs/
│   ├── public_topic_assignments.csv     # Dehydrated story IDs + topic assignments
│   ├── topic_info_public.csv            # Cluster metadata (no representative docs)
│   ├── merged_topic_summary.csv         # Merged cluster counts & title DC share
│   ├── local_topic_interpretations.csv  # Local c-TF-IDF phrases
│   ├── manual_topic_interpretations.csv # Blind human ground truth
│   ├── ollama_topic_interpretations.csv # Local qwen2.5:7b outputs
│   ├── llm_topic_interpretations.csv    # Cloud Gemini outputs
│   ├── topic_comparison_3way.csv        # Unified 3-way comparison table
│   └── evaluation_scorecard.csv         # Structured 14-topic audit scorecard
├── src/
│   ├── clean_titles.py
│   ├── run_bertopic.py
│   ├── merge_topics.py
│   ├── build_topic_evidence.py
│   ├── interpretation_schema.py
│   ├── interpret_topics_local.py
│   ├── interpret_topics_ollama.py
│   ├── interpret_topics_llm.py
│   ├── merge_3way_comparison.py
│   ├── export_dual_tables.py
│   ├── generate_charts_and_scorecard.py
│   └── generate_comparison_visual.py
├── requirements.txt
├── .gitignore
└── README.md
```