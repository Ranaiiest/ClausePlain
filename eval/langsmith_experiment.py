#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import contains_any, extraction_score, groundedness_score
from eval.run_eval import FIXTURES, load_corpus

BRIEFING_DATASET = "clauseplain-briefing"
ASK_DATASET = "clauseplain-ask"


def briefing_examples(docs: list[dict]) -> list[dict]:
    return [
        {
            "inputs": {"doc_id": d["doc_id"], "path": d["path"]},
            "outputs": {"gold": d.get("gold") or {}},
        }
        for d in docs
        if d.get("is_legal")
    ]


def ask_examples(docs: list[dict]) -> list[dict]:
    rows = []
    for d in docs:
        if not d.get("is_legal"):
            continue
        for qa in d.get("qa") or []:
            rows.append(
                {
                    "inputs": {"doc_id": d["doc_id"], "path": d["path"], "question": qa["question"]},
                    "outputs": {
                        "answerable": bool(qa.get("answerable", True)),
                        "answer_contains": qa.get("answer_contains") or [],
                    },
                }
            )
    return rows


# --- evaluators (LangSmith calls these with inputs / outputs / reference_outputs) ---


def extraction_evaluator(outputs: dict, reference_outputs: dict) -> dict:
    scores = extraction_score(outputs.get("analysis") or {}, reference_outputs.get("gold") or {})
    return {"results": [{"key": f"extraction_{k}", "score": v} for k, v in scores.items()]}


def groundedness_evaluator(outputs: dict, reference_outputs: dict) -> dict:
    answerable = bool(reference_outputs.get("answerable", True))
    answer = outputs.get("answer") or ""
    score = groundedness_score(answer, outputs.get("context") or "", answerable=answerable)
    needles = reference_outputs.get("answer_contains") or []
    if answerable and needles and not contains_any(answer, needles):
        score = min(score, 0.4)
    return {"key": "groundedness", "score": score}


def refusal_evaluator(outputs: dict, reference_outputs: dict) -> dict:
    """Scored only on unanswerable questions: did we refuse instead of inventing?"""
    if reference_outputs.get("answerable", True):
        return {"key": "refusal_correct", "score": None, "comment": "answerable question"}
    score = groundedness_score(outputs.get("answer") or "", "", answerable=False)
    return {"key": "refusal_correct", "score": score}


# --- runner ---


def _sync_dataset(client: Any, name: str, examples: list[dict], *, resync: bool) -> None:
    if client.has_dataset(dataset_name=name):
        if not resync:
            return
        client.delete_dataset(dataset_name=name)
    dataset = client.create_dataset(name, description="ClausePlain golden fixtures (eval/fixtures)")
    client.create_examples(dataset_id=dataset.id, examples=examples)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["ollama", "groq"], default="ollama")
    parser.add_argument("--resync", action="store_true", help="Recreate datasets from corpus.json")
    parser.add_argument("--only", choices=["briefing", "ask"], default=None)
    args = parser.parse_args()

    from langsmith import Client
    from langsmith.utils import LangSmithError

    from src.observability.tracing import tracing_enabled
    from src.product.prompts import PROMPT_VERSION
    from src.product.workspace import DocumentWorkspace
    from src.utils.config import llm_config_for_provider, load_config

    if not tracing_enabled():
        print("LANGSMITH_API_KEY is not set — nothing to send. Use eval/run_eval.py for local scores.")
        return 1

    config = load_config("configs/config.yaml", force_reload=True)
    config.llm = llm_config_for_provider(config, args.provider)
    ws = DocumentWorkspace(config)
    client = Client()
    try:
        client.has_dataset(dataset_name=BRIEFING_DATASET)
    except LangSmithError as exc:
        if "tracing keys" in str(exc):
            print(
                "This LANGSMITH_API_KEY is a tracing-only key: it can send traces but not read/write datasets.\n"
                "Create a Personal Access Token or Service Key in LangSmith → Settings → API Keys to run experiments."
            )
            return 1
        raise
    docs = load_corpus()["documents"]

    @cache
    def contract_id_for(path: str) -> str:
        contract = ws.ingest(ws.load_file(FIXTURES / path))
        return contract.contract_id

    def briefing_target(inputs: dict) -> dict:
        contract = ws.load_file(FIXTURES / inputs["path"])
        result = ws.analyze_contract(ws.ingest(contract))
        return {"analysis": result.analysis.model_dump() if result.analysis else {}}

    def ask_target(inputs: dict) -> dict:
        cid = contract_id_for(inputs["path"])
        answer, _latency, _cites = ws.ask(cid, inputs["doc_id"], inputs["question"])
        context, _ = ws.retrieve_for_question(cid, inputs["question"])
        return {"answer": answer, "context": context}

    metadata = {
        "provider": args.provider,
        "model": config.llm.model_name,
        "prompt_version": PROMPT_VERSION,
        "embedding": config.embedding.provider,
    }
    prefix = f"{args.provider}-{PROMPT_VERSION}"

    if args.only in (None, "briefing"):
        _sync_dataset(client, BRIEFING_DATASET, briefing_examples(docs), resync=args.resync)
        client.evaluate(
            briefing_target,
            data=BRIEFING_DATASET,
            evaluators=[extraction_evaluator],
            experiment_prefix=f"briefing-{prefix}",
            metadata=metadata,
            max_concurrency=0,
        )
    if args.only in (None, "ask"):
        _sync_dataset(client, ASK_DATASET, ask_examples(docs), resync=args.resync)
        client.evaluate(
            ask_target,
            data=ASK_DATASET,
            evaluators=[groundedness_evaluator, refusal_evaluator],
            experiment_prefix=f"ask-{prefix}",
            metadata=metadata,
            max_concurrency=0,
        )
    print(f"Done. Open LangSmith → Datasets → {BRIEFING_DATASET} / {ASK_DATASET} → Experiments.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
