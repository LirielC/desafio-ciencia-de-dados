from __future__ import annotations

from src.config import EVALUATION_QUERIES
from src.models import EvaluationResult
from src.search import SearchIndex, rank_results


def build_notes(query: str, hybrid_results, pure_results) -> list[str]:
    notes: list[str] = []
    hybrid_ids = [result.article.id for result in hybrid_results[:3]]
    pure_ids = [result.article.id for result in pure_results[:3]]
    if hybrid_ids != pure_ids:
        notes.append(f"O ranking hibrido alterou o top-3 para a query '{query}'.")
    else:
        notes.append(f"O ranking hibrido manteve o top-3 da busca vetorial para a query '{query}'.")

    notes.append(f"Top-3 vetorial: {pure_ids}")
    notes.append(f"Top-3 hibrido: {hybrid_ids}")
    return notes


def evaluate_queries(index: SearchIndex, top_k: int = 5) -> list[EvaluationResult]:
    results: list[EvaluationResult] = []
    for query in EVALUATION_QUERIES:
        pure = rank_results(query, index=index, top_k=top_k, hybrid=False)
        hybrid = rank_results(query, index=index, top_k=top_k, hybrid=True)
        results.append(
            EvaluationResult(
                query=query,
                pure_results=pure,
                hybrid_results=hybrid,
                notes=build_notes(query, hybrid, pure),
            )
        )
    return results
