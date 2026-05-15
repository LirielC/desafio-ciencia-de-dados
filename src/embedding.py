from __future__ import annotations

from dataclasses import asdict
import os
from typing import Iterable
from typing import TYPE_CHECKING

import numpy as np

from src.config import EMBEDDING_MODEL_NAME, EMBEDDINGS_PATH, INDEX_METADATA_PATH
from src.io_utils import read_json, save_embeddings, write_json
from src.models import NewsArticle

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def load_articles(clean_data_path) -> list[NewsArticle]:
    return [NewsArticle(**item) for item in read_json(clean_data_path)]


def get_model(model_name: str = EMBEDDING_MODEL_NAME) -> "SentenceTransformer":
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def generate_embeddings(
    articles: Iterable[NewsArticle],
    model: "SentenceTransformer" | None = None,
) -> np.ndarray:
    article_list = list(articles)
    encoder = model or get_model()
    embeddings = encoder.encode(
        [article.texto_para_embedding for article in article_list],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings


def persist_index(articles: list[NewsArticle], embeddings: np.ndarray) -> None:
    metadata = {
        "documents": [
            {
                "row_index": idx,
                "article": asdict(article),
            }
            for idx, article in enumerate(articles)
        ]
    }
    save_embeddings(EMBEDDINGS_PATH, embeddings)
    write_json(INDEX_METADATA_PATH, metadata)
