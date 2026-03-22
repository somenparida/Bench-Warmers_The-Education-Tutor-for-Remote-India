from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    chapter: str
    text: str
    page_start: int
    page_end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(payload: dict[str, Any]) -> "Chunk":
        return Chunk(**payload)


@dataclass
class RetrievalResult:
    chunks: list[Chunk]
    score_map: dict[str, float]
    pruned_chapters: list[str]


@dataclass
class UsageStats:
    prompt_chars: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_bytes: int
    estimated_cost_usd: float
