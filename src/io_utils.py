from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data: Any) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def save_embeddings(path: Path, embeddings: np.ndarray) -> None:
    ensure_parent(path)
    np.save(path, embeddings)


def load_embeddings(path: Path) -> np.ndarray:
    return np.load(path)
