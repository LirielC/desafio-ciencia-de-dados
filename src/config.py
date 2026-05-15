from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dados"
ARTIFACTS_DIR = BASE_DIR / "artefatos"

RAW_DATA_PATH = DATA_DIR / "noticias_brutas.json"
CLEAN_DATA_PATH = DATA_DIR / "noticias_limpas.json"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "embeddings.npy"
INDEX_METADATA_PATH = ARTIFACTS_DIR / "index_metadata.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_TOP_K = 5
SHORT_TEXT_THRESHOLD = 40
SEMANTIC_WEIGHT = 0.8
ANCHOR_WEIGHT = 0.2

EVALUATION_QUERIES = [
    "mudancas na taxa de juros",
    "mercado de trabalho e desemprego",
    "inflacao e precos ao consumidor",
]
