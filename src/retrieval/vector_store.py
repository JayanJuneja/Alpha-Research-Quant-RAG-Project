"""
FAISS vector store for dense retrieval.

Manages vector index creation, persistence, and similarity search.
Uses sentence-transformers for embedding generation.
"""

import pickle
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from config.logging_config import get_logger
from config.settings import settings
from src.ingestion.chunking.chunkers import Chunk

logger = get_logger(__name__)


class VectorStore:
    """
    FAISS-based vector store with sentence-transformer embeddings.

    Why FAISS over Chroma/Pinecone:
    - Runs locally with zero infrastructure cost
    - Scales to millions of vectors on a single machine
    - Same library used at Meta for production search
    - Shows you can manage indices directly, not just call APIs
    """

    def __init__(
        self,
        model_name: str | None = None,
        index_path: Path | None = None,
    ):
        self.model_name = model_name or settings.embedding.model
        self.index_path = index_path or settings.paths.vector_store
        self.dimension = settings.embedding.dimension

        self._model: SentenceTransformer | None = None
        self._index = None
        self._chunks: list[Chunk] = []
        self._id_map: dict[int, int] = {}  # FAISS idx → chunk list idx

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the embedding model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            # Update dimension from model
            self.dimension = self._model.get_sentence_embedding_dimension()
        return self._model

    @property
    def index(self):
        """Lazy-load or create the FAISS index."""
        if self._index is None:
            import faiss

            # Inner product (cosine similarity with normalized vectors)
            self._index = faiss.IndexFlatIP(self.dimension)
            logger.info(f"Created new FAISS index (dim={self.dimension})")
        return self._index

    @property
    def size(self) -> int:
        """Number of vectors in the index."""
        return self.index.ntotal if self._index else 0

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Generate normalized embeddings for a list of texts.

        Returns L2-normalized vectors for cosine similarity via inner product.
        """
        logger.info(f"Embedding {len(texts)} texts (batch_size={batch_size})")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=True,  # L2 normalize for cosine sim via IP
            convert_to_numpy=True,
        )

        return embeddings.astype(np.float32)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """
        Embed and add chunks to the vector store.

        Args:
            chunks: List of Chunk objects to add.

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        texts = [c.to_retrieval_text() for c in chunks]
        embeddings = self.embed_texts(texts)

        start_idx = len(self._chunks)
        self.index.add(embeddings)

        for i, chunk in enumerate(chunks):
            faiss_idx = start_idx + i
            self._id_map[faiss_idx] = len(self._chunks)
            self._chunks.append(chunk)

        logger.info(f"Added {len(chunks)} chunks to vector store (total: {self.size})")
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
        only: list[int] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """
        Search for the most relevant chunks given a query.

        Args:
            query: Search query text.
            top_k: Number of results to return.
            threshold: Minimum similarity score (0-1).
            only: Restrict the search to these vector positions.

        Returns:
            List of (Chunk, score) tuples, sorted by relevance.
        """
        top_k = top_k or settings.retrieval.top_k
        threshold = threshold or settings.retrieval.similarity_threshold

        if self.size == 0:
            logger.warning("Vector store is empty — no results")
            return []

        query_embedding = self.embed_texts([query])
        k = min(top_k, self.size)

        params = None
        if only is not None:
            import faiss

            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(only))
        scores, indices = self.index.search(query_embedding, k, params=params)

        results: list[tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if score < threshold:
                continue

            chunk_idx = self._id_map.get(int(idx), int(idx))
            if chunk_idx < len(self._chunks):
                results.append((self._chunks[chunk_idx], float(score)))

        logger.info(
            f"Vector search: '{query[:50]}...' → {len(results)} results "
            f"(top score: {results[0][1]:.4f})"
            if results
            else f"Vector search: '{query[:50]}...' → 0 results"
        )

        return results

    def save(self, name: str = "default") -> Path:
        """Persist the index and chunk metadata to disk."""
        import faiss

        self.index_path.mkdir(parents=True, exist_ok=True)

        index_file = self.index_path / f"{name}.faiss"
        meta_file = self.index_path / f"{name}_meta.pkl"

        faiss.write_index(self.index, str(index_file))

        with open(meta_file, "wb") as f:
            pickle.dump(
                {
                    "chunks": self._chunks,
                    "id_map": self._id_map,
                    "model_name": self.model_name,
                    "dimension": self.dimension,
                },
                f,
            )

        logger.info(f"Saved vector store '{name}' ({self.size} vectors)")
        return index_file

    def load(self, name: str = "default") -> bool:
        """Load a persisted index from disk."""
        import faiss

        index_file = self.index_path / f"{name}.faiss"
        meta_file = self.index_path / f"{name}_meta.pkl"

        if not index_file.exists() or not meta_file.exists():
            logger.warning(f"Index '{name}' not found at {self.index_path}")
            return False

        self._index = faiss.read_index(str(index_file))

        with open(meta_file, "rb") as f:
            meta = pickle.load(f)
            self._chunks = meta["chunks"]
            self._id_map = meta["id_map"]
            self.dimension = meta["dimension"]

        logger.info(f"Loaded vector store '{name}' ({self.size} vectors)")
        return True

    def clear(self) -> None:
        """Clear the index and all metadata."""
        self._index = None
        self._chunks = []
        self._id_map = {}
        logger.info("Vector store cleared")

    @property
    def chunks(self) -> list[Chunk]:
        """The stored chunks, in vector order (not a copy)."""
        return self._chunks

    def get_all_chunks(self) -> list[Chunk]:
        """Get all stored chunks."""
        return self._chunks.copy()

    def get_documents(self) -> list[str]:
        """Get unique document IDs in the store."""
        return list({c.document_id for c in self._chunks})
