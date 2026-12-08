from __future__ import annotations

import hashlib
import struct
from typing import Protocol

import numpy as np
import requests

from src.utils.config import EmbeddingConfig, resolve_secret
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return mat / norms


class HashEmbedder:
    """Fast deterministic bag-of-hashes embedder for offline eval / CI."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._dim = int(config.dimension)

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        rows = [self._embed_one(t) for t in texts]
        mat = np.vstack(rows)
        return _l2_normalize(mat) if self.config.normalize_embeddings else mat

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = (text or "").lower().split()
        if not tokens:
            tokens = ["empty"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            # Use 8-byte chunks as unsigned ints to pick dimensions / signs.
            for i in range(0, 32, 8):
                val = struct.unpack(">Q", digest[i : i + 8])[0]
                idx = val % self._dim
                sign = 1.0 if (val & 1) == 0 else -1.0
                vec[idx] += sign
        return vec


class APIEmbedder:
    """OpenAI-compatible embeddings HTTP client (OpenAI / Groq-compatible / Voyage / Jina)."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._dim = int(config.dimension)
        self._api_key = resolve_secret(config.api_key_env)
        if not self._api_key and config.provider != "ollama":
            # Soft-fail to hash in local/dev when key missing.
            logger.warning(
                "Missing {} for embedding provider '{}'; using hash embeddings.",
                config.api_key_env,
                config.provider,
            )
            self._fallback = HashEmbedder(config)
        else:
            self._fallback = None

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        if self._fallback is not None:
            return self._fallback.embed_texts(texts)

        out: list[np.ndarray] = []
        batch = max(1, self.config.batch_size)
        for i in range(0, len(texts), batch):
            chunk = texts[i : i + batch]
            out.append(self._embed_batch(chunk))
        mat = np.vstack(out)
        if mat.shape[1] != self._dim:
            self._dim = mat.shape[1]
        return _l2_normalize(mat) if self.config.normalize_embeddings else mat

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        url = f"{self.config.base_url.rstrip('/')}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.config.model_name, "input": texts}
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        items = sorted(data.get("data") or [], key=lambda x: x.get("index", 0))
        vectors = [np.asarray(item["embedding"], dtype=np.float32) for item in items]
        return np.vstack(vectors)


class OllamaEmbedder:
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._dim = int(config.dimension)
        self._model = config.ollama_model or config.model_name
        self._root = config.ollama_base_url.rstrip("/")

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        rows = []
        for text in texts:
            resp = requests.post(
                f"{self._root}/api/embeddings",
                json={"model": self._model, "prompt": text},
                timeout=60,
            )
            resp.raise_for_status()
            emb = np.asarray(resp.json().get("embedding") or [], dtype=np.float32)
            if emb.size == 0:
                raise RuntimeError("Ollama returned empty embedding")
            rows.append(emb)
            self._dim = emb.shape[0]
        mat = np.vstack(rows)
        return _l2_normalize(mat) if self.config.normalize_embeddings else mat

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


_SHARED: dict[str, Embedder] = {}


def build_embedder(config: EmbeddingConfig) -> Embedder:
    provider = (config.provider or "hash").lower()
    if provider == "hash":
        return HashEmbedder(config)
    if provider == "ollama":
        return OllamaEmbedder(config)
    if provider in {"openai", "voyage", "jina"}:
        return APIEmbedder(config)
    logger.warning("Unknown embedding provider '{}'; using hash.", provider)
    return HashEmbedder(config)


def get_shared_embedder(config: EmbeddingConfig) -> Embedder:
    key = f"{config.provider}:{config.model_name}:{config.ollama_model}:{config.dimension}"
    if key not in _SHARED:
        _SHARED[key] = build_embedder(config)
        logger.info("Embedder ready provider={} dim={}", config.provider, _SHARED[key].dimension)
    return _SHARED[key]
