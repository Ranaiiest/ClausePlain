#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import (
    contains_any,
    extraction_score,
    groundedness_score,
    mean,
    percentile,
    prf,
)
from src.embeddings.embedder import get_shared_embedder
from src.ingestion.schemas import Contract
from src.preprocessing.chunker import AdaptiveChunker
from src.preprocessing.cleaner import TextCleaner
from src.product.gate import classify_legal_text
from src.storage.memory import MemoryVectorStore
from src.utils.config import load_config
from src.utils.helpers import save_json

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CORPUS_PATH = FIXTURES / "corpus.json"
RESULTS = Path(__file__).resolve().parent / "results"


def load_corpus() -> dict:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def read_doc(rel: str) -> str:
    return (FIXTURES / rel).read_text(encoding="utf-8")


def eval_gate(docs: list[dict]) -> dict:
    y_true = [bool(d["is_legal"]) for d in docs]
    y_pred = [classify_legal_text(read_doc(d["path"]), min_words=20).is_legal for d in docs]
    out = prf(y_true, y_pred)
    out["n"] = len(docs)
    return out


def eval_retrieval(config, docs: list[dict]) -> dict:
    store = MemoryVectorStore()
    embedder = get_shared_embedder(config.embedding)
    chunker = AdaptiveChunker(config.chunking)
    cleaner = TextCleaner()
    hits = []
    rr = []
    latencies = []
    for doc in docs:
        if not doc.get("is_legal"):
            continue
        text = cleaner.clean_contract_text(doc["doc_id"], read_doc(doc["path"]))
        contract = Contract(
            contract_id=doc["doc_id"], title=doc["doc_id"], raw_text=text,
            source_format="txt", source_path="", page_count=1,
        )
        if store.contract_has_chunks(contract.contract_id):
            store.delete_contract(contract.contract_id)
        chunks = chunker.chunk_contract(contract)
        embs = embedder.embed_texts([c.text for c in chunks])
        store.add_chunks(chunks, embs)
        for qa in doc.get("qa") or []:
            if not qa.get("must_retrieve"):
                continue
            t0 = time.perf_counter()
            retrieved = store.query(embedder.embed_query(qa["question"]), config.retrieval.top_k, contract_id=doc["doc_id"])
            latencies.append(time.perf_counter() - t0)
            rank = None
            for i, r in enumerate(retrieved, 1):
                if contains_any(r.text, qa["must_retrieve"]):
                    rank = i
                    break
            hits.append(1.0 if rank else 0.0)
            rr.append(1.0 / rank if rank else 0.0)
    return {
        "n": len(hits),
        "hit_at_k": mean(hits),
        "mrr": mean(rr),
        "k": config.retrieval.top_k,
        "latency_p50_s": round(percentile(latencies, 50), 4),
        "latency_p95_s": round(percentile(latencies, 95), 4),
    }


def eval_live(config, docs: list[dict], provider: str) -> dict:
    from src.product.prompts import PROMPT_VERSION
    from src.product.workspace import DocumentWorkspace
    from src.utils.config import llm_config_for_provider

    config.llm = llm_config_for_provider(config, provider)
    ws = DocumentWorkspace(config)
    extraction = []
    grounded = []
    refusal_acc = []
    analyze_lat = []
    ask_lat = []
    token_est = []
    for doc in [d for d in docs if d.get("is_legal")]:
        path = FIXTURES / doc["path"]
        result = ws.analyze_file(path)
        analyze_lat.append(result.latency_seconds)
        pred = result.analysis.model_dump() if result.analysis else {}
        extraction.append(extraction_score(pred, doc.get("gold") or {})["overall"])
        # rough token proxy
        token_est.append(max(1, len(ws.doc_store.get_text(result.contract.contract_id) or "") // 4))
        for qa in doc.get("qa") or []:
            answer, lat, _cites = ws.ask(result.contract.contract_id, doc["doc_id"], qa["question"])
            ask_lat.append(lat)
            emb = ws.embedder.embed_query(qa["question"])
            hits = ws.vector_store.query(emb, config.retrieval.top_k, contract_id=result.contract.contract_id)
            context = "\n".join(h.text for h in hits)
            g = groundedness_score(answer, context, answerable=bool(qa.get("answerable", True)))
            if qa.get("answerable") and qa.get("answer_contains") and not contains_any(answer, qa["answer_contains"]):
                g = min(g, 0.4)
            grounded.append(g)
            if not qa.get("answerable", True):
                refusal_acc.append(1.0 if g >= 0.99 else 0.0)
    return {
        "provider": provider,
        "model": config.llm.model_name,
        "prompt_version": PROMPT_VERSION,
        "n_docs": sum(1 for d in docs if d.get("is_legal")),
        "extraction_accuracy": mean(extraction),
        "groundedness": mean(grounded),
        "hallucination_proxy": round(1.0 - mean(grounded), 4) if grounded else None,
        "refusal_accuracy": mean(refusal_acc) if refusal_acc else None,
        "analyze_latency_p50_s": round(percentile(analyze_lat, 50), 4),
        "analyze_latency_p95_s": round(percentile(analyze_lat, 95), 4),
        "ask_latency_p50_s": round(percentile(ask_lat, 50), 4),
        "ask_latency_p95_s": round(percentile(ask_lat, 95), 4),
        "est_tokens_per_contract_p50": round(percentile(token_est, 50), 1),
    }


def write_md(summary: dict, path: Path) -> None:
    off = summary["offline"]
    live = summary.get("live")
    lines = [
        "# ClausePlain eval results",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
        "## Offline",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Legal gate precision / recall / F1 | **{off['gate']['precision']*100:.1f}% / {off['gate']['recall']*100:.1f}% / {off['gate']['f1']*100:.1f}%** |",
        f"| Legal gate accuracy | **{off['gate']['accuracy']*100:.1f}%** ({off['gate']['n']} docs) |",
        f"| Retrieval Hit@{off['retrieval']['k']} | **{off['retrieval']['hit_at_k']*100:.1f}%** |",
        f"| Retrieval MRR | **{off['retrieval']['mrr']:.3f}** |",
        f"| Retrieval latency p50 / p95 | {off['retrieval']['latency_p50_s']}s / {off['retrieval']['latency_p95_s']}s |",
        "",
    ]
    if live:
        live_meta = []
        if live.get("generated_at"):
            live_meta.append(f"Live run: `{live['generated_at']}`")
        if live.get("model"):
            live_meta.append(f"model `{live['model']}`")
        if live.get("prompt_version"):
            live_meta.append(f"prompt `{live['prompt_version']}`")
        lines += [
            "## Live LLM",
            "",
            *([" · ".join(live_meta), ""] if live_meta else []),
            "| Metric | Value |",
            "|---|---|",
            f"| Provider | `{live['provider']}` |",
            f"| Extraction accuracy | **{live['extraction_accuracy']*100:.1f}%** |",
            f"| Groundedness | **{live['groundedness']*100:.1f}%** |",
            f"| Hallucination proxy | {live['hallucination_proxy']*100:.1f}% |",
            f"| Refusal accuracy | {((live['refusal_accuracy'] or 0)*100):.1f}% |",
            f"| Analyze p50 / p95 | {live['analyze_latency_p50_s']}s / {live['analyze_latency_p95_s']}s |",
            f"| Ask p50 / p95 | {live['ask_latency_p50_s']}s / {live['ask_latency_p95_s']}s |",
            f"| Est. tokens / contract (p50) | {live['est_tokens_per_contract_p50']} |",
            "",
        ]
    else:
        lines += ["## Live LLM", "", "_Not run. Use `--live --provider ollama|groq`._", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--provider", choices=["ollama", "groq"], default="ollama")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config, force_reload=True)
    docs = load_corpus()["documents"]
    offline = {"gate": eval_gate(docs), "retrieval": eval_retrieval(config, docs)}
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "offline": offline,
        "live": None,
    }
    if args.live:
        summary["live"] = eval_live(config, docs, args.provider)
        summary["live"]["generated_at"] = summary["generated_at"]
    else:
        # Live runs are slow and need a model; keep the last published live block.
        previous = RESULTS / "latest.json"
        if previous.exists():
            summary["live"] = json.loads(previous.read_text(encoding="utf-8")).get("live")
    RESULTS.mkdir(parents=True, exist_ok=True)
    save_json(summary, RESULTS / "latest.json")
    write_md(summary, RESULTS / "latest.md")
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {RESULTS / 'latest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
