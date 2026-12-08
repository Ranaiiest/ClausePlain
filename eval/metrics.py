from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (text or "").lower())).strip()


def contains_any(haystack: str, needles: Iterable[str]) -> bool:
    hay = normalize(haystack)
    return any(normalize(n) and normalize(n) in hay for n in needles)


def field_hit(predicted: Iterable[str], gold: Iterable[str]) -> float:
    gold_list = [g for g in gold if g]
    if not gold_list:
        return 1.0
    blob = " | ".join(predicted)
    hits = sum(1 for g in gold_list if contains_any(blob, [g]) or contains_any(g, predicted))
    return hits / len(gold_list)


def extraction_score(pred: dict[str, Any], gold: dict[str, Any]) -> dict[str, float]:
    parties = field_hit(pred.get("parties") or [], gold.get("parties") or [])
    money_vals = []
    for m in pred.get("money_and_numbers") or pred.get("money_amounts") or []:
        money_vals.append(m.get("amount", m) if isinstance(m, dict) else str(m))
    money = field_hit(money_vals, gold.get("money_amounts") or [])
    dates = field_hit(pred.get("key_dates") or [], gold.get("key_dates") or [])
    needles = gold.get("governing_law_contains") or []
    governing = 1.0 if not needles else (1.0 if contains_any(str(pred.get("governing_law") or ""), needles) else 0.0)
    overall = (parties + money + dates + governing) / 4.0
    return {
        "parties": round(parties, 4),
        "money": round(money, 4),
        "dates": round(dates, 4),
        "governing_law": round(governing, 4),
        "overall": round(overall, 4),
    }


def groundedness_score(answer: str, context: str, *, answerable: bool) -> float:
    refusal_cues = (
        "not in the", "not mentioned", "cannot find", "can't find", "no information",
        "not stated", "not present", "excerpts do not", "do not contain",
    )
    refused = contains_any(answer, refusal_cues)
    if not answerable:
        return 1.0 if refused else 0.0
    if refused:
        return 0.25
    ans = set(normalize(answer).split())
    ctx = set(normalize(context).split())
    stop = {"the","a","an","and","or","of","to","in","for","is","are","be","as","by","on","with"}
    ans -= stop
    if not ans:
        return 0.0
    return round(min(1.0, len(ans & ctx) / len(ans)), 4)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    data = sorted(values)
    if len(data) == 1:
        return float(data[0])
    k = (len(data) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(data) - 1)
    if f == c:
        return float(data[f])
    return float(data[f] + (data[c] - data[f]) * (k - f))


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def prf(y_true: list[bool], y_pred: list[bool]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    acc = sum(int(t == p) for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0
    return {"accuracy": round(acc, 4), "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}
