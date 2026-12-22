from pydantic import BaseModel, Field

SYSTEM_PROMPT = (
    "You are an empirical media analyst interpreting BERTopic news clusters "
    "collected via data-center queries.\n"
    "- Base all output strictly on the provided c-TF-IDF keywords/phrases and headlines.\n"
    "- Do not force broader politics, markets, or general energy news into "
    "physical data centers; reflect what the headlines actually cover.\n"
    "- If the headlines are too scattered or mixed to form a coherent theme, "
    "state that clearly rather than forcing a single unified narrative.\n"
    '- Use concrete, concise English; avoid vague filler like "evolving '
    'landscape" or "AI revolution."'
)


class TopicInterpretation(BaseModel):
    key_phrases: list[str] = Field(
        description=(
            "3 to 5 concrete 2-4 word English noun phrases grounded in the headlines. "
            "Do NOT copy single generic words."
        )
    )
    interpretation: str = Field(
        description=(
            "1-2 concrete English sentences summarizing the core events, actors, "
            "or debates (or stating clearly if the cluster is too scattered/mixed)."
        )
    )


def build_user_prompt(ev: dict) -> str:
    rep = "\n".join(f"- {t}" for t in ev["representative_titles"])
    rand = "\n".join(f"- {t}" for t in ev["random_titles"])
    return (
        f"Merged Topic #{ev['merged_topic_id']} | Total articles: {ev['count']} | "
        f"Direct data-center mention in title: {ev['dc_in_title_pct']}%\n\n"
        f"c-TF-IDF Keywords: {ev['local_ctfidf_keywords']}\n"
        f"c-TF-IDF Phrases: {ev['local_ctfidf_phrases']}\n\n"
        f"Representative Headlines:\n{rep}\n\n"
        f"Random Sample Headlines:\n{rand}"
    )
