# Semantic Search Engine for Economic News

## Summary

This repository contains a Python solution for the FGV IBRE Data Science technical challenge. The proposed task is to build a small semantic search engine for a corpus of economic news, covering three connected stages:

1. raw text cleaning and preprocessing
2. embedding generation with `sentence-transformers`
3. semantic search with relevance ranking

The solution was designed to be reproducible, compact enough to be easily audited, and still analytically defensible. Instead of relying only on vector similarity, the search engine combines embeddings with a lightweight structural layer based on themes and anchors from the economic domain.

## Challenge goal

The challenge asks for a system capable of:

- handling noisy text
- representing each article semantically
- receiving a free-text query
- returning the most relevant articles in the corpus
- clearly documenting implementation decisions and qualitative evaluation

The goal here was not to build production infrastructure, but to demonstrate technical judgment in:

- text processing
- data modeling
- use of language models
- reasoning about semantic relevance

## Core idea behind the solution

The core idea was to treat the problem as an information retrieval task over a small corpus with real textual noise. In this setting, embeddings are important, but they are not always sufficient to produce the best final ranking. News about interest rates, inflation, economic activity, and credit often share vocabulary and macroeconomic context.

Because of that, the solution was divided into two layers:

1. semantic layer:
   uses embeddings to capture similarity of meaning between query and document
2. structural layer:
   uses a simple economic taxonomy to reinforce documents that are more aligned with the dominant theme of the query

In practice, the system first measures semantic proximity and then adjusts the ranking with additional domain signals.

## Diagrams

The diagrams below help visualize the pipeline and the search architecture:

- [Overall solution flow](Diagramas/Untitled-2026-05-15-1705.png)
- [Hybrid search conceptual architecture](Diagramas/Untitled-2026-05-15-17051.png)
- [Query execution flow](Diagramas/Untitled-2026-05-15-17052.png)

Inline preview:

![Overall solution flow](Diagramas/Untitled-2026-05-15-1705.png)

![Hybrid search conceptual architecture](Diagramas/Untitled-2026-05-15-17051.png)

![Query execution flow](Diagramas/Untitled-2026-05-15-17052.png)

## Project structure

```text
desafio-ciencia-de-dados-ibre/
|-- README.md
|-- PLANO_EXECUCAO.md
|-- requirements.txt
|-- Diagramas/
|-- dados/
|   |-- noticias_brutas.json
|   `-- noticias_limpas.json
|-- artefatos/
|   |-- embeddings.npy
|   `-- index_metadata.json
`-- src/
    |-- __init__.py
    |-- cleaning.py
    |-- config.py
    |-- embedding.py
    |-- evaluate.py
    |-- io_utils.py
    |-- main.py
    |-- models.py
    |-- search.py
    `-- taxonomy.py
```

## Code architecture

### `src/cleaning.py`

Responsible for Stage 1. It performs:

- HTML parsing with `BeautifulSoup`
- HTML entity decoding
- editorial metadata removal
- removal of trailing editorial calls and institutional links
- whitespace, line break, and punctuation normalization
- `texto_para_embedding` construction
- quality flag assignment

### `src/models.py`

Defines the main project structures:

- `NewsArticle`
- `SearchResult`
- `EvaluationResult`

These structures keep the pipeline explicit and make the contract between stages clearer.

### `src/taxonomy.py`

Contains the economic taxonomy used for structural ranking reinforcement. This module defines:

- economic themes
- associated term dictionaries
- anchor extraction per document
- theme inference from text
- lightweight query term expansion

Themes currently considered:

- `juros`
- `inflacao`
- `mercado_trabalho`
- `atividade`
- `setor_externo`
- `credito`

### `src/embedding.py`

Responsible for Stage 2. It performs:

- loading the `sentence-transformers` model
- generating embeddings for cleaned articles
- vector normalization
- persisting the matrix to `artefatos/embeddings.npy`
- saving index metadata to `artefatos/index_metadata.json`

### `src/search.py`

Responsible for Stage 3. It performs:

- index loading
- query embedding generation
- cosine similarity computation against all documents
- auxiliary anchor and theme score computation
- combination of semantic and structural scores
- final ranking of results

### `src/evaluate.py`

Runs the required challenge queries and compares:

- pure vector search
- hybrid search

### `src/main.py`

Exposes the project CLI. Main commands:

- `clean`
- `embed`
- `search`
- `evaluate`

### `src/config.py`

Centralizes configuration such as:

- file paths
- model name
- ranking weights
- default top-k size

### `src/io_utils.py`

Groups reading and writing of:

- JSON files
- `.npy` files

## Data structures used

The solution uses simple structures, but they are appropriate for the corpus size:

- `list[NewsArticle]` to represent the set of articles
- `numpy.ndarray` for the embedding matrix
- `dict` for metadata, configuration, and taxonomies
- `set` for anchors and themes, making intersections and comparisons efficient

This choice was intentional. Since the corpus has only 20 articles, there is no need for an external vector database or approximate nearest neighbor indexing. The value here is in pipeline clarity and result traceability.

## Stage 1. Text cleaning and preprocessing

The raw texts contain several kinds of noise:

- HTML tags
- HTML entities
- multiple line breaks
- excessive spaces
- timestamps and editorial metadata
- edge cases with very short content

The cleaning step was implemented in layers:

1. convert HTML to plain text
2. unescape HTML entities
3. remove metadata such as `Publicado em:`
4. remove trailing calls such as `Leia o comunicado completo...`
5. normalize whitespace and punctuation
6. identify very short or shallow articles

The cleaned data is stored in:

- [dados/noticias_limpas.json](dados/noticias_limpas.json)

Important decision:

- numbers, percentages, and monetary values were preserved because they are semantically relevant in economic news

## Stage 2. Embedding generation

The selected model was:

- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

### Model justification

This model was chosen for four reasons:

- it has multilingual support and works well with Portuguese
- it is lightweight enough for simple reproduction
- it is well suited for a small corpus
- it provides a good balance between quality and computational cost

The embedded text for each document was built as:

`title + cleaned_text + source`

This choice increases the semantic density of the document representation. The title summarizes the main point of the article, and the source adds context about the type of content.

## Stage 3. Semantic search

### How the search works

When the user submits a query:

1. the query is normalized
2. the system generates the query embedding
3. cosine similarity against all documents is computed
4. the query is also analyzed through the economic taxonomy
5. an auxiliary score based on anchors and themes is computed
6. both scores are combined into the final ranking

### Ranking formula

The final ranking uses the following combination:

```text
final_score = 0.80 * semantic_score + 0.20 * anchor_score
```

The `anchor_score` considers, among other factors:

- overlap between query terms and document anchors
- theme coverage
- thematic focus of the document
- specific bonus for queries involving `consumer`, `IPCA`, and `IPC`
- mild penalty for very short or only tangential documents

### Why hybrid search

In a small corpus, pure vector search can confuse:

- interest rate and inflation articles
- economic activity and labor market articles
- credit and monetary policy articles

The structural layer was added specifically to reduce these relative false positives.

## How to run

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Generate the cleaned dataset

```bash
python -m src.main clean
```

### 3. Generate embeddings

```bash
python -m src.main embed
```

### 4. Run a search

```bash
python -m src.main search --query "mudancas na taxa de juros" --top-k 5
```

### 5. Run the challenge query evaluation

```bash
python -m src.main evaluate
```

## Results for the required queries

The required queries were tested in two modes:

- pure vector search
- hybrid search

### Query 1. `mudancas na taxa de juros`

Hybrid top-5:

- `1` Copom maintains Selic at 13.75% for the fourth consecutive meeting
- `6` Copom starts a rate-cutting cycle and reduces Selic to 13.25%
- `11` Selic is expected to fall to 9% by the end of 2024
- `10` Total credit in Brazil reaches BRL 5.6 trillion
- `7` Household delinquency rises to 6.3%

Interpretation:

- the top-3 is strongly aligned with the topic
- the hybrid layer improved tie-breaking between rate-focused articles and only correlated ones

### Query 2. `mercado de trabalho e desemprego`

Hybrid top-5:

- `14` Youth unemployment in Brazil remains concerning despite general improvement
- `4` Unemployment rate falls to 7.9% in the second quarter
- `19` Service sector grows 0.6% in June and exceeds expectations
- `17` Consumer confidence rises for the fourth month in a row
- `15` Exchange rate: the Brazilian real strengthens with a better external and fiscal environment

Interpretation:

- the first two results are the most directly relevant
- item `19` is still reasonable because it connects services, consumption, and labor market improvement
- results `17` and `15` are more peripheral, which reflects a natural limitation of a very small corpus

### Query 3. `inflacao e precos ao consumidor`

Hybrid top-5:

- `9` Producer inflation (IPA) slows and pressure on final prices decreases
- `2` July IPCA posts 0.12%, the lowest result for the month since 2006
- `16` IGP-M records its third consecutive deflation in August
- `11` Selic is expected to fall to 9% by the end of 2024
- `17` Consumer confidence rises for the fourth month in a row

Interpretation:

- pure vector search was pulling less adherent articles, such as GDP expectations and monetary policy context
- the hybrid reranking started prioritizing documents centered on inflation and consumer prices
- the final top-3 became more coherent with the intended meaning of the query

## Qualitative evaluation

### Strengths

- simple and reproducible pipeline
- robust cleaning for the kinds of noise present in the dataset
- appropriate use of `sentence-transformers`
- good retrieval quality for rate and unemployment queries
- clear ranking improvement for the inflation query after reranking

### Limitations

- very small corpus
- no formally annotated relevance ground truth
- the structural layer is heuristic, not supervised
- nearby macroeconomic documents can still compete with each other in some queries

## Design decisions

Some decisions were especially important to final quality:

- do not remove numbers, percentages, or currencies
- preserve titles in the vector representation
- keep short articles in the corpus, but mark them with quality flags
- avoid overengineering given the small dataset size

## Possible next steps

If this solution were extended beyond the challenge, the most natural next steps would be:

- add formal metrics such as `Precision@K`
- implement a cross-encoder reranker for the initial top-n
- enrich economic entity extraction
- generate 2D embedding visualizations for cluster inspection

## Reproducibility notes

- the first `embed` run downloads the model from Hugging Face
- on Windows, the Hugging Face cache may show a symlink warning; this does not prevent execution
- item `id=18` was intentionally kept as an edge case of very short text

## Main delivery files

- pipeline code: [src](src)
- raw data: [dados/noticias_brutas.json](dados/noticias_brutas.json)
- cleaned data: [dados/noticias_limpas.json](dados/noticias_limpas.json)
- index artifacts: [artefatos](artefatos)
- execution plan: [PLANO_EXECUCAO.md](PLANO_EXECUCAO.md)
