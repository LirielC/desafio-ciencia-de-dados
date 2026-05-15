from __future__ import annotations

import argparse
import json

from src.cleaning import clean_dataset
from src.config import CLEAN_DATA_PATH, DEFAULT_TOP_K
from src.embedding import generate_embeddings, load_articles, persist_index
from src.evaluate import evaluate_queries
from src.search import SearchIndex, rank_results


def command_clean() -> None:
    articles = clean_dataset()
    print(f"Dataset limpo gerado com {len(articles)} noticias em {CLEAN_DATA_PATH}.")


def command_embed() -> None:
    articles = load_articles(CLEAN_DATA_PATH)
    embeddings = generate_embeddings(articles)
    persist_index(articles, embeddings)
    print(f"Embeddings gerados para {len(articles)} noticias.")


def command_search(query: str, top_k: int, pure: bool) -> None:
    index = SearchIndex.load()
    results = rank_results(query, index=index, top_k=top_k, hybrid=not pure)
    payload = [
        {
            "id": result.article.id,
            "titulo": result.article.titulo,
            "fonte": result.article.fonte,
            "data": result.article.data,
            "semantic_score": round(result.semantic_score, 4),
            "anchor_score": round(result.anchor_score, 4),
            "final_score": round(result.final_score, 4),
            "matched_anchors": result.matched_anchors,
            "matched_themes": result.matched_themes,
        }
        for result in results
    ]
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def command_evaluate(top_k: int) -> None:
    index = SearchIndex.load()
    evaluations = evaluate_queries(index=index, top_k=top_k)
    payload = []
    for item in evaluations:
        payload.append(
            {
                "query": item.query,
                "pure_results": [result.article.id for result in item.pure_results],
                "hybrid_results": [result.article.id for result in item.hybrid_results],
                "notes": item.notes,
            }
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mini motor de busca semantico para noticias economicas.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("clean", help="Limpa o dataset bruto.")
    subparsers.add_parser("embed", help="Gera embeddings para as noticias limpas.")

    search_parser = subparsers.add_parser("search", help="Executa uma busca semantica.")
    search_parser.add_argument("--query", required=True, help="Consulta em texto livre.")
    search_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    search_parser.add_argument("--pure", action="store_true", help="Desabilita o re-ranqueamento hibrido.")

    evaluate_parser = subparsers.add_parser("evaluate", help="Roda as queries de validacao.")
    evaluate_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "clean":
        command_clean()
    elif args.command == "embed":
        command_embed()
    elif args.command == "search":
        command_search(query=args.query, top_k=args.top_k, pure=args.pure)
    elif args.command == "evaluate":
        command_evaluate(top_k=args.top_k)


if __name__ == "__main__":
    main()
