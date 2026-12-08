from __future__ import annotations

import re

from src.observability.tracing import annotate, traceable

_REFUSAL = (
    "I can't find that in the uploaded document excerpts. "
    "The provided passages do not contain enough information to answer."
)

_REFUSAL_CUES = (
    "not in the",
    "not mentioned",
    "cannot find",
    "can't find",
    "no information",
    "not stated",
    "not present",
    "excerpts do not",
    "do not contain",
    "doesn't say",
    "does not say",
    "i don't know",
)


def looks_like_refusal(answer: str) -> bool:
    text = (answer or "").lower()
    return any(cue in text for cue in _REFUSAL_CUES)


def _overlap_ratio(answer: str, context: str) -> float:
    stop = {
        "the", "a", "an", "and", "or", "of", "to", "in", "for", "is", "are", "be",
        "as", "by", "on", "with", "this", "that", "it", "from",
    }
    a = {t for t in re.sub(r"[^a-z0-9]+", " ", (answer or "").lower()).split() if t not in stop}
    c = {t for t in re.sub(r"[^a-z0-9]+", " ", (context or "").lower()).split()}
    if not a:
        return 0.0
    return len(a & c) / len(a)


@traceable("guardrail_refusal")
def enforce_refusal(answer: str, context: str, *, min_overlap: float = 0.18) -> str:
    """If the answer is not grounded in retrieved context, return a strict refusal."""
    text = (answer or "").strip()
    if not text:
        annotate(refusal_action="replaced", refusal_reason="empty_answer", tags=["refusal_replaced"])
        return _REFUSAL
    if looks_like_refusal(text):
        annotate(refusal_action="model_refused", tags=["model_refused"])
        return text
    overlap = round(_overlap_ratio(text, context), 4)
    if overlap < min_overlap:
        annotate(
            refusal_action="replaced",
            refusal_reason="low_overlap",
            overlap=overlap,
            tags=["refusal_replaced"],
        )
        return _REFUSAL
    annotate(refusal_action="passed", overlap=overlap)
    return text
