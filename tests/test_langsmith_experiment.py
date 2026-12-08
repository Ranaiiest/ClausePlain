from eval.langsmith_experiment import (
    ask_examples,
    briefing_examples,
    extraction_evaluator,
    groundedness_evaluator,
    refusal_evaluator,
)
from eval.run_eval import load_corpus


def test_examples_cover_corpus():
    docs = load_corpus()["documents"]
    legal = [d for d in docs if d.get("is_legal")]
    assert len(briefing_examples(docs)) == len(legal)
    assert len(ask_examples(docs)) == sum(len(d.get("qa") or []) for d in legal)
    assert all("question" in e["inputs"] for e in ask_examples(docs))


def test_extraction_evaluator_returns_per_field_scores():
    gold = {"parties": ["Acme Corp"], "money_amounts": ["$500"], "key_dates": [], "governing_law_contains": []}
    pred = {"parties": ["Acme Corp"], "money_and_numbers": [{"amount": "$500"}], "key_dates": []}
    out = extraction_evaluator({"analysis": pred}, {"gold": gold})
    results = {r["key"]: r["score"] for r in out["results"]}
    assert results["extraction_parties"] == 1.0
    assert results["extraction_money"] == 1.0
    assert "extraction_overall" in results


def test_refusal_evaluator_only_scores_unanswerable():
    assert refusal_evaluator({"answer": "x"}, {"answerable": True})["score"] is None
    refused = {"answer": "I can't find that in the uploaded document excerpts."}
    assert refusal_evaluator(refused, {"answerable": False})["score"] == 1.0
    assert refusal_evaluator({"answer": "The CEO earns $9M."}, {"answerable": False})["score"] == 0.0


def test_groundedness_penalizes_missing_expected_answer():
    out = {"answer": "Confidentiality lasts forever.", "context": "Confidentiality lasts three years."}
    ref = {"answerable": True, "answer_contains": ["three"]}
    assert groundedness_evaluator(out, ref)["score"] <= 0.4
