from __future__ import annotations

from pydantic import BaseModel


class Contract(BaseModel):
    contract_id: str
    title: str
    raw_text: str
    source_format: str
    source_path: str | None = None
    page_count: int = 0

    @property
    def word_count(self) -> int:
        return len(self.raw_text.split())
