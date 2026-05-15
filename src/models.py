from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class NewsArticle:
    id: int
    titulo: str
    texto_bruto: str
    texto_limpo: str
    texto_para_embedding: str
    data: str
    fonte: str
    tokens_ancora: list[str] = field(default_factory=list)
    temas: list[str] = field(default_factory=list)
    flags_qualidade: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchResult:
    article: NewsArticle
    semantic_score: float
    anchor_score: float
    final_score: float
    matched_anchors: list[str] = field(default_factory=list)
    matched_themes: list[str] = field(default_factory=list)


@dataclass
class EvaluationResult:
    query: str
    pure_results: list[SearchResult]
    hybrid_results: list[SearchResult]
    notes: list[str] = field(default_factory=list)
