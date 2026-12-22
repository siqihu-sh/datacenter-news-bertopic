import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd
from interpretation_schema import SYSTEM_PROMPT, TopicInterpretation, build_user_prompt

EVIDENCE_JSON = Path("outputs/topic_evidence.json")
OUT_CSV = Path("outputs/ollama_topic_interpretations.csv")
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"

JSON_FORMAT_HINT = (
    '\n\nOutput ONLY a valid JSON object matching this exact structure:\n'
    '{"key_phrases": ["phrase 1", "phrase 2", "phrase 3"], '
    '"interpretation": "1-2 concise sentences under 50 words."}'
)


def call_ollama(prompt: str) -> TopicInterpretation:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT + JSON_FORMAT_HINT},
            {"role": "user", "content": prompt},
        ],
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 256,
            "num_ctx": 4096,
        },
    }
    data = json.dumps(payload).encode("utf-8")

    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                OLLAMA_URL,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw = body["message"]["content"]
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            parsed = json.loads(raw)
            if isinstance(parsed.get("key_phrases"), str):
                parsed["key_phrases"] = [
                    p.strip() for p in re.split(r"[|,]", parsed["key_phrases"]) if p.strip()
                ]
            return TopicInterpretation.model_validate(parsed)
        except Exception as e:
            if attempt == 3:
                raise
            print(f"  Retry {attempt}/3 after error: {e}", flush=True)
            time.sleep(2 * attempt)


def main() -> None:
    evidence = json.loads(EVIDENCE_JSON.read_text(encoding="utf-8"))
    rows = []

    for ev in evidence:
        tid = ev["merged_topic_id"]
        t0 = time.time()
        print(f"Calling Ollama ({MODEL}) for Topic #{tid}...", flush=True)
        res = call_ollama(build_user_prompt(ev))
        elapsed = time.time() - t0

        rows.append({
            "merged_topic_id": tid,
            "count": ev["count"],
            "dc_in_title_pct": ev["dc_in_title_pct"],
            "ollama_key_phrases": " | ".join(res.key_phrases),
            "ollama_interpretation": res.interpretation,
        })
        print(f"=== Topic #{tid} ({elapsed:.1f}s) ===")
        print(f"Phrases: {' | '.join(res.key_phrases)}")
        print(f"Summary: {res.interpretation}\n", flush=True)

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"Saved to {OUT_CSV}")


if __name__ == "__main__":
    main()
