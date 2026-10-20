"""
Generate in-character lines through any OpenAI-compatible chat endpoint.

Works with a hosted provider that serves Gemma 2 9B, or with a local Ollama server.

Hosted provider (example):
    pip install openai
    export HF_TOKEN=...        # never commit a key
    python -m src.generation.generate_api --source b --personality prompts/source_b.txt \
        --base-url https://router.huggingface.co/v1 \
        --model "google/gemma-2-9b-it:featherless-ai" \
        --key-env HF_TOKEN

Local Ollama (no key needed):
    python -m src.generation.generate_api --source b --personality prompts/source_b.txt \
        --base-url http://localhost:11434/v1 --model gemma2:9b

Every source (A, B, C) uses the same provider, model string, template, decoding
settings, and scenarios file. Only the personality text changes between sources.

Writes, to results/generations/:
    <run_id>.jsonl          one record per scenario (full prompt, raw and cleaned output,
                            plus the provider's response id and the model name it reports)
    <run_id>.manifest.json  provider host, model string, decoding settings, template,
                            library versions, and a sha256 of every input

Everything goes in one user message (no system role), which works with Gemma 2's template.
Hosted models can change or be retired without notice, and temperature=0 is not guaranteed
to give identical text on every call. Treat the saved outputs as the data, and do not
regenerate them casually.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import openai
from openai import OpenAI

TEMPERATURE = 0
MAX_TOKENS = 80

TEMPLATE = """You are writing dialogue for a video game character.

Character personality:
{personality}

Scenario:
{scenario}

The player says: "{player_line}"

Write Astarion's reply as a single line of dialogue, in his own voice. \
Output only the line itself, with no quotation marks, narration, or stage directions."""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(text):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[0].strip('"') if lines else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="label for this run, e.g. a, b, c")
    ap.add_argument("--personality", required=True, help="text file holding the personality description")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="exact model string the provider uses")
    ap.add_argument("--key-env", default="OPENAI_API_KEY", help="name of the environment variable holding the key")
    ap.add_argument("--seed", type=int, default=None, help="only if the provider supports a seed parameter")
    ap.add_argument("--scenarios", default="data/scenarios/scenarios.csv")
    ap.add_argument("--out-dir", default="results/generations")
    args = ap.parse_args()

    host = urlparse(args.base_url).netloc
    local = host.startswith(("localhost", "127.0.0.1"))
    api_key = os.environ.get(args.key_env, "local" if local else "")
    if not api_key:
        raise SystemExit(f"Set the {args.key_env} environment variable (and never commit it).")
    client = OpenAI(base_url=args.base_url, api_key=api_key)

    personality = Path(args.personality).read_text(encoding="utf-8").strip()
    with open(args.scenarios, newline="", encoding="utf-8") as f:
        scenarios = list(csv.DictReader(f))

    run_id = f"{args.source}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kwargs = dict(model=args.model, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
    if args.seed is not None:
        kwargs["seed"] = args.seed

    records = []
    for row in scenarios:
        prompt = TEMPLATE.format(personality=personality, scenario=row["scenario"], player_line=row["player_line"])
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(messages=[{"role": "user", "content": prompt}], **kwargs)
                break
            except (openai.RateLimitError, openai.APIConnectionError):
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))
        raw = resp.choices[0].message.content or ""
        rec = dict(run_id=run_id, source=args.source, scenario_id=int(row["id"]),
                   scenario=row["scenario"], player_line=row["player_line"],
                   prompt=prompt, output_raw=raw, output=clean(raw),
                   response_id=getattr(resp, "id", None), response_model=getattr(resp, "model", None),
                   created_utc=datetime.now(timezone.utc).isoformat())
        records.append(rec)
        print(f"[{row['id']}] Scenario: {row['scenario']}\n    Player:   {row['player_line']}\n"
              f"    Astarion: {rec['output']}\n")

    with open(out_dir / f"{run_id}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = dict(
        run_id=run_id, source=args.source, provider_host=host, model=args.model,
        decoding=dict(temperature=TEMPERATURE, max_tokens=MAX_TOKENS, seed=args.seed),
        template=TEMPLATE,
        personality_file=args.personality, personality_sha256=sha256(args.personality),
        scenarios_file=args.scenarios, scenarios_sha256=sha256(args.scenarios),
        python=platform.python_version(), openai_sdk=openai.__version__,
    )
    (out_dir / f"{run_id}.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / (run_id + '.jsonl')}")


if __name__ == "__main__":
    main()