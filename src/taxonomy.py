from __future__ import annotations

import re
import unicodedata


THEME_TAXONOMY: dict[str, set[str]] = {
    "juros": {"juros", "selic", "copom", "taxa", "monetaria", "focus", "aperto", "corte"},
    "inflacao": {"inflacao", "ipca", "igp-m", "ipa", "ipc", "precos", "consumidor", "desinflacao", "deflacao"},
    "mercado_trabalho": {"desemprego", "trabalho", "ocupacao", "renda", "pnad", "emprego", "informal"},
    "atividade": {"pib", "servicos", "agropecuaria", "agronegocio", "industria", "crescimento", "economia"},
    "setor_externo": {"cambio", "dolar", "exportacoes", "importacoes", "balanca", "superavit", "real"},
    "credito": {"credito", "inadimplencia", "endividamento", "divida", "financeiro", "banco"},
}


QUERY_SYNONYMS: dict[str, set[str]] = {
    "juros": {"juros", "selic", "copom", "taxa"},
    "desemprego": {"desemprego", "trabalho", "emprego", "ocupacao", "pnad", "renda"},
    "inflacao": {"inflacao", "ipca", "igp-m", "ipa", "ipc", "precos", "consumidor", "deflacao", "desinflacao"},
}


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\-]+", normalize_text(text))


def extract_anchors(text: str) -> list[str]:
    tokens = set(tokenize(text))
    anchors: set[str] = set()
    for terms in THEME_TAXONOMY.values():
        for term in terms:
            if term in tokens:
                anchors.add(term)
    return sorted(anchors)


def infer_themes_from_text(text: str) -> list[str]:
    tokens = set(tokenize(text))
    themes: list[str] = []
    for theme, terms in THEME_TAXONOMY.items():
        if tokens.intersection(terms):
            themes.append(theme)
    return themes


def expand_query_terms(query: str) -> set[str]:
    query_tokens = set(tokenize(query))
    expanded = set(query_tokens)
    for root, synonyms in QUERY_SYNONYMS.items():
        if root in query_tokens or query_tokens.intersection(synonyms):
            expanded.update(synonyms)
    return expanded
