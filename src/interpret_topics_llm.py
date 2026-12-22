import json
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from interpretation_schema import SYSTEM_PROMPT, TopicInterpretation, build_user_prompt

load_dotenv(".env")
client = genai.Client()

EVIDENCE_JSON = Path("outputs/topic_evidence.json")
OUT_CSV = Path("outputs/llm_topic_interpretations.csv")
MODEL = "gemini-3.5-flash-lite"


def call_gemini(prompt: str) -> TopicInterpretation:
    schema = TopicInterpretation.model_json_schema()
    for attempt in range(1, 4):
        try:
            r = client.interactions.create(
                model=MODEL,
                system_instruction=SYSTEM_PROMPT,
                input=prompt,
                response_format=schema,
                generation_config={"temperature": 0.1},
            )
            raw = getattr(r, "output_text", None) or r.outputs[-1].text
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            return TopicInterpretation.model_validate_json(raw)
        except Exception as e:
            if attempt == 3:
                raise
            print(f"  Retry {attempt}/3 after error: {e}", flush=True)
            time.sleep(3 * attempt)


def main() -> None:
    evidence = json.loads(EVIDENCE_JSON.read_text(encoding="utf-8"))
    rows = []

    for ev in evidence:
        tid = ev["merged_topic_id"]
        print(f"Calling Gemini ({MODEL}) for Topic #{tid}...", flush=True)
        res = call_gemini(build_user_prompt(ev))

        rows.append({
            "merged_topic_id": tid,
            "count": ev["count"],
            "dc_in_title_pct": ev["dc_in_title_pct"],
            "gemini_key_phrases": " | ".join(res.key_phrases),
            "gemini_interpretation": res.interpretation,
        })
        print(f"=== Topic #{tid} ===")
        print(f"Phrases: {' | '.join(res.key_phrases)}")
        print(f"Summary: {res.interpretation}\n", flush=True)
        time.sleep(2)

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"Saved to {OUT_CSV}")


if __name__ == "__main__":
    main()
