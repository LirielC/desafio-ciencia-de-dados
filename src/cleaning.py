from __future__ import annotations

import html
import re
from typing import Any

from bs4 import BeautifulSoup

from src.config import CLEAN_DATA_PATH, RAW_DATA_PATH, SHORT_TEXT_THRESHOLD
from src.io_utils import read_json, write_json
from src.models import NewsArticle
from src.taxonomy import extract_anchors, infer_themes_from_text


EDITORIAL_PATTERNS = [
    re.compile(r"^\s*publicado em:\s*[\d/\-]+(?:\s+às\s+\d{1,2}h\d{2})?\s*", re.IGNORECASE),
    re.compile(r"^\s*\d{2}/\d{2}/\d{4}\s*(?:[-—|]\s*\d{1,2}h\d{2})?(?:\s*\|\s*[\wÀ-ÿ ]+)?\s*", re.IGNORECASE),
    re.compile(r"^\s*nota à imprensa\s*", re.IGNORECASE),
]

TAIL_PATTERNS = [
    re.compile(r"(leia o comunicado completo\s+em.*)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"(dados completos dispon[ií]veis\s+em.*)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"(acesse a pnad cont[ií]nua completa.*)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"(veja a cota[cç][aã]o completa\s+em.*)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"(para acessar o relat[oó]rio completo.*)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"(fonte:\s*mdic.*)$", re.IGNORECASE | re.DOTALL),
]


def html_to_text(text: str) -> str:
    paragraph_marker = " PARAGRAPH_BREAK_TOKEN "
    text = re.sub(r"<br\s*/?>", paragraph_marker, text, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", paragraph_marker, text, flags=re.IGNORECASE)
    decoded = html.unescape(text)
    soup = BeautifulSoup(decoded, "html.parser")
    plain_text = soup.get_text(separator=" ")
    plain_text = html.unescape(plain_text)
    plain_text = plain_text.replace(paragraph_marker, "\n\n")
    return plain_text


def normalize_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n(?!\n)", " ", text)
    text = re.sub(r" *\n\n *", "\n\n", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip()


def strip_editorial_noise(text: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    cleaned = text

    for pattern in EDITORIAL_PATTERNS:
        updated = pattern.sub("", cleaned, count=1)
        if updated != cleaned:
            cleaned = updated
            flags.append("metadado_editorial_removido")

    for pattern in TAIL_PATTERNS:
        updated = pattern.sub("", cleaned)
        if updated != cleaned:
            cleaned = updated
            flags.append("chamada_editorial_final_removida")

    return cleaned.strip(), sorted(set(flags))


def build_embedding_text(title: str, body: str, source: str) -> str:
    return f"{title}. {body}. Fonte: {source}".strip()


def clean_news_record(record: dict[str, Any]) -> NewsArticle:
    plain_text = html_to_text(record["texto"])
    plain_text, removal_flags = strip_editorial_noise(plain_text)
    plain_text = normalize_whitespace(plain_text)

    flags = list(removal_flags)
    if len(plain_text) < SHORT_TEXT_THRESHOLD:
        flags.append("texto_muito_curto")
    if len(plain_text.split()) <= 3:
        flags.append("possivel_conteudo_raso")

    embedding_text = build_embedding_text(record["titulo"], plain_text, record["fonte"])
    anchors = extract_anchors(f"{record['titulo']} {plain_text}")
    themes = infer_themes_from_text(f"{record['titulo']} {plain_text}")

    return NewsArticle(
        id=record["id"],
        titulo=record["titulo"],
        texto_bruto=record["texto"],
        texto_limpo=plain_text,
        texto_para_embedding=embedding_text,
        data=record["data"],
        fonte=record["fonte"],
        tokens_ancora=anchors,
        temas=themes,
        flags_qualidade=sorted(set(flags)),
    )


def clean_dataset(input_path=RAW_DATA_PATH, output_path=CLEAN_DATA_PATH) -> list[NewsArticle]:
    raw_records = read_json(input_path)
    articles = [clean_news_record(record) for record in raw_records]
    write_json(output_path, [article.to_dict() for article in articles])
    return articles
