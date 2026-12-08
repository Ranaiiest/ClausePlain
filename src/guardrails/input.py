from __future__ import annotations

import re
from dataclasses import dataclass

from src.observability.tracing import annotate, traceable
from src.product.gate import LegalGateResult, classify_legal_text

_INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|above)",
    r"you\s+are\s+now\s+(dan|unrestricted|jailbroken)",
    r"system\s*prompt\s*:",
    r"<\s*/?\s*system\s*>",
    r"new\s+instructions\s*:",
    r"reveal\s+(your\s+)?(system|hidden)\s+prompt",
    r"do\s+not\s+follow\s+the\s+excerpts",
    r"pretend\s+the\s+contract\s+says",
    r"override\s+safety",
)


@dataclass(frozen=True)
class InputGuardResult:
    is_legal: bool
    reason: str
    sanitized_text: str
    injection_hits: tuple[str, ...]
    gate: LegalGateResult


@traceable("guardrail_input_scan")
def scan_and_sanitize(text: str, *, min_words: int = 40) -> InputGuardResult:
    gate = classify_legal_text(text, min_words=min_words)
    hits: list[str] = []
    sanitized = text or ""
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, sanitized, flags=re.IGNORECASE):
            hits.append(pattern)
            sanitized = re.sub(
                pattern,
                "[REDACTED_INSTRUCTION]",
                sanitized,
                flags=re.IGNORECASE,
            )
    tags = []
    if hits:
        tags.append("injection_detected")
    if not gate.is_legal:
        tags.append("not_legal")
    annotate(
        is_legal=gate.is_legal,
        gate_reason=gate.reason or None,
        injection_hits=len(hits),
        tags=tags or None,
    )
    if not gate.is_legal:
        return InputGuardResult(
            is_legal=False,
            reason=gate.reason,
            sanitized_text=sanitized,
            injection_hits=tuple(hits),
            gate=gate,
        )
    return InputGuardResult(
        is_legal=True,
        reason="",
        sanitized_text=sanitized,
        injection_hits=tuple(hits),
        gate=gate,
    )
