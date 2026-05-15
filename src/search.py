from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import ANCHOR_WEIGHT, CLEAN_DATA_PATH, DEFAULT_TOP_K, INDEX_METADATA_PATH, SEMANTIC_WEIGHT
from src.embedding import get_model, load_articles
from src.io_utils import load_embeddings, read_json
from src.models import NewsArticle, SearchResult
from src.taxonomy import expand_query_terms, infer_themes_from_text, normalize_text


@dataclass
class SearchIndex:
    articles: list[NewsArticle]
    embeddings: np.ndarray

    @classmethod
    def load(cls, clean_data_path=CLEAN_DATA_PATH, embeddings_path=None) -> "SearchIndex":
        from src.config import EMBEDDINGS_PATH

        path = embeddings_path or EMBEDDINGS_PATH
        return cls(
            articles=load_articles(clean_data_path),
            embeddings=load_embeddings(path),
        )


def cosine_scores(query_embedding: np.ndarray, document_embeddings: np.ndarray) -> np.ndarray:
    return np.dot(document_embeddings, query_embedding)


def compute_anchor_score(query: str, article: NewsArticle) -> tuple[float, list[str], list[str]]:
    query_terms = expand_query_terms(query)
    matched_anchors = sorted(set(article.tokens_ancora).intersection(query_terms))
    query_themes = set(infer_themes_from_text(query))
    matched_themes = sorted(set(article.temas).intersection(query_themes))
    query_text = normalize_text(query)

    relevant_doc_anchor_ratio = len(matched_anchors) / max(1, len(article.tokens_ancora))
    query_anchor_ratio = len(matched_anchors) / max(1, len(query_terms))
    theme_coverage_ratio = len(matched_themes) / max(1, len(query_themes))
    anchor_ratio = (
        (0.45 * relevant_doc_anchor_ratio)
        + (0.35 * query_anchor_ratio)
        + (0.20 * theme_coverage_ratio)
    )

    theme_bonus = 0.15 if matched_themes else 0.0
    focus_bonus = 0.0
    mixed_theme_penalty = 0.0
    if len(query_themes) == 1 and matched_themes:
        if len(article.temas) == 1:
            focus_bonus = 0.15
        elif len(article.temas) == 2:
            focus_bonus = 0.05
        elif len(article.temas) >= 3:
            mixed_theme_penalty = -0.10

    consumer_bonus = 0.0
    if "consumidor" in query_text:
        consumer_terms = {"consumidor", "ipca", "ipc"}
        consumer_matches = consumer_terms.intersection(article.tokens_ancora)
        if consumer_matches:
            consumer_bonus = 0.12 if len(article.temas) == 1 else 0.04

    short_penalty = -0.05 if "texto_muito_curto" in article.flags_qualidade else 0.0
    score = max(
        0.0,
        min(
            1.0,
            anchor_ratio + theme_bonus + focus_bonus + consumer_bonus + mixed_theme_penalty + short_penalty,
        ),
    )
    return score, matched_anchors, matched_themes


def rank_results(
    query: str,
    index: SearchIndex,
    top_k: int = DEFAULT_TOP_K,
    hybrid: bool = True,
    model=None,
) -> list[SearchResult]:
    encoder = model or get_model()
    normalized_query = normalize_text(query)
    query_embedding = encoder.encode(
        normalized_query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    semantic_scores = cosine_scores(query_embedding, index.embeddings)

    results: list[SearchResult] = []
    for article, semantic_score in zip(index.articles, semantic_scores):
        anchor_score, matched_anchors, matched_themes = compute_anchor_score(query, article)
        final_score = float(semantic_score)
        if hybrid:
            final_score = (SEMANTIC_WEIGHT * float(semantic_score)) + (ANCHOR_WEIGHT * anchor_score)

        results.append(
            SearchResult(
                article=article,
                semantic_score=float(semantic_score),
                anchor_score=anchor_score,
                final_score=final_score,
                matched_anchors=matched_anchors,
                matched_themes=matched_themes,
            )
        )

    results.sort(key=lambda item: item.final_score, reverse=True)
    return results[:top_k]


def load_index_metadata(metadata_path=INDEX_METADATA_PATH) -> dict:
    return read_json(metadata_path)
