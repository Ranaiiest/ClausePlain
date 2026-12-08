#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.product.prompts import PROMPT_VERSION
from src.product.workspace import DocumentWorkspace
from src.utils.config import llm_config_for_provider, load_config
from src.utils.helpers import save_json

DOC = ROOT / "eval/fixtures/docs/offer_letter_riya.txt"
OUT = ROOT / "eval/results/provider_benchmark.json"


def main() -> int:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--providers",
        nargs="+",
        choices=["ollama", "groq"],
        default=["ollama"],
        help="Providers to run on the same fixture.",
    )
    args = p.parse_args()

    rows = []
    for provider in args.providers:
        config = load_config("configs/config.yaml", force_reload=True)
        config.llm = llm_config_for_provider(config, provider)
        try:
            ws = DocumentWorkspace(config)
            t0 = time.perf_counter()
            result = ws.analyze_file(DOC)
            analysis = result.analysis
            rows.append({
                "provider": provider,
                "model": result.model_name,
                "wall_seconds": round(time.perf_counter() - t0, 3),
                "llm_latency_s": result.latency_seconds,
                "parties_found": len(analysis.parties) if analysis else 0,
                "money_found": len(analysis.money_and_numbers) if analysis else 0,
                "dates_found": len(analysis.key_dates) if analysis else 0,
            })
        except Exception as exc:
            rows.append({"provider": provider, "skipped": True, "notes": str(exc)})

    payload = {
        "document": str(DOC.relative_to(ROOT)),
        "prompt_version": PROMPT_VERSION,
        "results": rows,
    }
    save_json(payload, OUT)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
