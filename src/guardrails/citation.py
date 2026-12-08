from __future__ import annotations

import re
from typing import Any

from src.observability.tracing import annotate, traceable
from src.product.schemas import DocumentAnalysis, MoneyTerm


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _contains(haystack: str, needle: str) -> bool:
    n = _norm(needle)
    if len(n) < 3:
        return False
    return n in _norm(haystack)


def _digits(text: str) -> str:
    return re.sub(r"[^\d]", "", text or "")


@traceable("guardrail_citation_verify")
def verify_analysis(analysis: DocumentAnalysis, source_text: str) -> DocumentAnalysis:
    """Flag/strip unverified amounts, dates, and excerpts against source text."""
    source = source_text or ""
    verification: dict[str, Any] = {
        "source_chars": len(source),
        "money": [],
        "dates": [],
        "excerpts": {"checked": 0, "grounded": 0},
    }

    cleaned_money: list[MoneyTerm] = []
    for item in analysis.money_and_numbers:
        grounded = _contains(source, item.amount) or (
            bool(item.excerpt) and _contains(source, item.excerpt)
        )
        if not grounded and item.amount:
            dig = _digits(item.amount)
            grounded = len(dig) >= 3 and dig in _digits(source)
        verification["money"].append({"amount": item.amount, "grounded": grounded})
        if grounded:
            cleaned_money.append(item)

    cleaned_dates: list[str] = []
    for value in analysis.key_dates:
        grounded = _contains(source, value)
        if not grounded:
            tokens = re.findall(r"\d{1,4}", value)
            grounded = any(tok in source for tok in tokens if len(tok) >= 2)
        verification["dates"].append({"value": value, "grounded": grounded})
        if grounded:
            cleaned_dates.append(value)

    payload = analysis.model_dump()
    payload["money_and_numbers"] = [m.model_dump() for m in cleaned_money]
    payload["key_dates"] = cleaned_dates

    for key in ("clauses", "obligations", "conditions", "timelines", "rights_and_restrictions"):
        kept = []
        for raw in payload.get(key) or []:
            excerpt = raw.get("excerpt") or ""
            verification["excerpts"]["checked"] += 1
            grounded = (not excerpt) or _contains(source, excerpt[:120])
            if grounded:
                verification["excerpts"]["grounded"] += 1
                kept.append(raw)
            elif not excerpt:
                kept.append(raw)
        payload[key] = kept

    verified = DocumentAnalysis.model_validate(payload)
    object.__setattr__(verified, "verification", verification)

    money_dropped = sum(1 for m in verification["money"] if not m["grounded"])
    dates_dropped = sum(1 for d in verification["dates"] if not d["grounded"])
    excerpts_dropped = verification["excerpts"]["checked"] - verification["excerpts"]["grounded"]
    annotate(
        money_dropped=money_dropped,
        dates_dropped=dates_dropped,
        excerpts_dropped=excerpts_dropped,
        tags=["citations_stripped"] if (money_dropped or dates_dropped or excerpts_dropped) else None,
    )
    return verified
