"""
Hybrid retrieval pipeline: Dense + Sparse + Reranking.

This is the key technical differentiator of AlphaResearch.

Architecture:
1. Dense retrieval (FAISS) — semantic similarity
2. Sparse retrieval (BM25) — keyword matching
3. Reciprocal Rank Fusion — combines both result sets
4. Cross-encoder reranking — precision refinement on top-k

Why hybrid matters for finance:
- Dense search finds semantically similar content ("revenue growth" ≈ "sales increase")
- BM25 catches exact terms that embeddings miss ("P/E ratio of 15.3", "AAPL")
- RRF combines both without needing to tune weights manually
- Reranking with a cross-encoder gives the final precision boost
"""

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from config.logging_config import get_logger
from config.settings import settings
from src.ingestion.chunking.chunkers import Chunk
from src.ingestion.enrichment.financial_statements import number_density, statements_for_query
from src.retrieval.query_filter import scope_chunks
from src.retrieval.vector_store import VectorStore

logger = get_logger(__name__)

STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have how if in is it its "
    "of on or s that the their there this to was we were what when which who with you your".split()
)


@dataclass
class RetrievalResult:
    """A single retrieval result with score and provenance."""

    chunk: Chunk
    score: float
    retrieval_method: str  # "dense", "sparse", "hybrid", "reranked"
    rank: int = 0

    @property
    def citation(self) -> str:
        return self.chunk.to_citation()


class BM25Retriever:
    """
    BM25 sparse keyword retriever.

    Critical for financial queries where exact terms matter:
    - Ticker symbols: "AAPL", "NVDA"
    - Specific metrics: "P/E ratio of 15.3"
    - Filing references: "10-K", "Item 7A"
    - Exact dollar amounts: "$147.7 billion"

    Pure embedding search would miss these exact matches.
    """

    def __init__(self):
        self._index: BM25Okapi | None = None
        self._chunks: list[Chunk] = []

    def build_index(self, chunks: list[Chunk]) -> None:
        """Build BM25 index from chunks."""
        self._chunks = chunks
        tokenized = [self._tokenize(c.to_retrieval_text()) for c in chunks]
        self._index = BM25Okapi(tokenized)
        logger.info(f"Built BM25 index with {len(chunks)} documents")

    def search(
        self, query: str, top_k: int = 20, only: list[int] | None = None
    ) -> list[tuple[Chunk, float]]:
        """Search using BM25 scoring, optionally restricted to some chunk positions."""
        if self._index is None or not self._chunks:
            return []

        tokens = self._tokenize(query)
        if only is None:
            positions = np.arange(len(self._chunks))
            scores = self._index.get_scores(tokens)
        else:
            positions = np.asarray(only)
            scores = np.asarray(self._index.get_batch_scores(tokens, only))

        # Get top-k indices
        top = np.argsort(scores)[::-1][:top_k]

        results = []
        for i in top:
            if scores[i] > 0:
                results.append((self._chunks[positions[i]], float(scores[i])))

        return results

    def _tokenize(self, text: str) -> list[str]:
        """
        Lowercase words and numbers, without punctuation, stopwords or plural "s".

        Splitting on spaces alone left "revenue?" and "3m's" as terms that match nothing.
        """
        tokens = re.findall(r"[a-z]+|\d+(?:[.,]\d+)*[a-z]*", text.lower())
        return [
            t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
            for t in tokens
            if t not in STOPWORDS
        ]


class CrossEncoderReranker:
    """
    Cross-encoder reranker for precision on the final top-k.

    Bi-encoders (FAISS) encode query and document independently → fast but approximate.
    Cross-encoders jointly encode query-document pairs → slow but precise.

    The two-stage pattern: retrieve 20 with bi-encoder, rerank to top 5 with
    cross-encoder. This is how Google, Bing, and Cohere do production search.
    """

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.retrieval.reranker_model
        self._model = None

    @property
    def model(self):
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info(f"Loading reranker: {self.model_name}")
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        results: list[tuple[Chunk, float]],
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        """
        Rerank results using cross-encoder scoring.

        Args:
            query: The search query.
            results: Initial retrieval results (chunk, score) pairs.
            top_k: Number of results to return after reranking.

        Returns:
            Reranked (chunk, score) pairs.
        """
        top_k = top_k or settings.retrieval.rerank_top_k

        if not results:
            return []

        # Create query-document pairs for cross-encoder
        pairs = [(query, chunk.to_retrieval_text()) for chunk, _ in results]

        # Score all pairs
        scores = self.model.predict(pairs)

        # Combine with chunks and sort
        scored = [(results[i][0], float(scores[i])) for i in range(len(results))]
        scored.sort(key=lambda x: x[1], reverse=True)

        reranked = scored[:top_k]

        logger.info(
            f"Reranked {len(results)} → {len(reranked)} results "
            f"(top score: {reranked[0][1]:.4f} → {reranked[-1][1]:.4f})"
            if reranked
            else "Reranked: 0 results"
        )

        return reranked


class HybridRetriever:
    """
    Hybrid retrieval combining dense, sparse, and reranking.

    Pipeline:
    1. FAISS dense search → top_k candidates (semantic similarity)
    2. BM25 sparse search → top_k candidates (keyword matching)
    3. Reciprocal Rank Fusion → merged and scored list
    4. Cross-encoder rerank → final top_k precision results

    This is the complete retrieval pipeline and the technical core of AlphaResearch.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        enable_reranker: bool = True,
    ):
        self.vector_store = vector_store
        self.bm25 = BM25Retriever()
        self.reranker = CrossEncoderReranker() if enable_reranker else None
        self._bm25_built = False

    def build_index(self, chunks: list[Chunk] | None = None) -> None:
        """Build/rebuild the BM25 index from vector store chunks."""
        if chunks is None:
            chunks = self.vector_store.get_all_chunks()
        self.bm25.build_index(chunks)
        self._bm25_built = True

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
        use_reranker: bool = True,
    ) -> list[RetrievalResult]:
        """
        Full hybrid retrieval pipeline.

        Args:
            query: Search query.
            top_k: Number of candidates from each retriever.
            rerank_top_k: Final number of results after reranking.
            use_reranker: Whether to apply cross-encoder reranking.

        Returns:
            List of RetrievalResult objects, sorted by relevance.
        """
        top_k = top_k or settings.retrieval.top_k
        rerank_top_k = rerank_top_k or settings.retrieval.rerank_top_k

        # 0. Keep to the filings the question names, if it names any
        scope = scope_chunks(query, self.vector_store.chunks)

        # 1. Dense retrieval
        dense_results = self.vector_store.search(query, top_k=top_k, only=scope)

        # 2. Sparse retrieval (build BM25 on first call if needed)
        if not self._bm25_built:
            self.build_index()

        sparse_results = self.bm25.search(query, top_k=top_k, only=scope)

        # 3. Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            k=60,  # RRF constant
        )

        logger.info(
            f"Hybrid retrieval: dense={len(dense_results)}, "
            f"sparse={len(sparse_results)}, fused={len(fused)}"
        )

        # 4. Rerank (if enabled and model available)
        if use_reranker and self.reranker and fused:
            reranked = self.reranker.rerank(
                query,
                fused[:top_k],  # Rerank top candidates
                top_k=rerank_top_k,
            )
            method = "reranked"
            final_results = reranked
        else:
            final_results = fused[:rerank_top_k]
            method = "hybrid"

        # 5. Put the statement a figure or ratio comes from in front
        statements = self._statement_chunks(query, scope)[: max(rerank_top_k - 2, 0)]
        if statements:
            ids = {chunk.chunk_id for chunk, _ in statements}
            others = [r for r in final_results if r[0].chunk_id not in ids]
            final_results = (statements + others)[:rerank_top_k]

        # Convert to RetrievalResult objects
        return [
            RetrievalResult(
                chunk=chunk,
                score=score,
                retrieval_method=method,
                rank=i + 1,
            )
            for i, (chunk, score) in enumerate(final_results)
        ]

    def _statement_chunks(self, query: str, scope: list[int] | None) -> list[tuple[Chunk, float]]:
        """
        The financial statements the question needs, one page each (two if it runs over).

        Only when the question names a company: otherwise there is no telling
        whose balance sheet to show. Annual reports win over quarterly ones,
        and later filings over earlier ones.
        """
        needed = statements_for_query(query)
        if scope is None or not needed:
            return []

        chunks = [self.vector_store.chunks[i] for i in scope]
        found = []
        for name in needed:
            pages = [c for c in chunks if c.metadata.get("statement") == name]
            if not pages:
                continue
            best = max(
                pages,
                key=lambda c: (
                    c.filing_type == "10-K",
                    c.fiscal_period,
                    self._statements_nearby(c, chunks),
                    number_density(c.content),
                ),
            )
            # A long balance sheet can run over two pages
            neighbours = [
                c
                for c in pages
                if c.document_id == best.document_id
                and abs((c.page_number or 0) - (best.page_number or 0)) <= 1
            ]
            found.extend((c, 1.0) for c in neighbours)
        return found

    @staticmethod
    def _statements_nearby(page: Chunk, chunks: list[Chunk]) -> int:
        """
        How many kinds of statement sit within four pages of this one.

        The main statements are printed together. A segment or parent-only
        balance sheet elsewhere in the filing usually stands alone.
        """
        return len(
            {
                c.metadata["statement"]
                for c in chunks
                if c.metadata.get("statement")
                and c.document_id == page.document_id
                and abs((c.page_number or 0) - (page.page_number or 0)) <= 4
            }
        )

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[tuple[Chunk, float]],
        sparse_results: list[tuple[Chunk, float]],
        k: int = 60,
    ) -> list[tuple[Chunk, float]]:
        """
        Reciprocal Rank Fusion (RRF) to combine dense and sparse results.

        RRF score = Σ 1/(k + rank_i) for each result list
        Where k is a constant (typically 60) that controls rank influence.

        Why RRF over simple score interpolation:
        - Dense and sparse scores are on different scales (not comparable)
        - RRF only uses rank positions, making it scale-invariant
        - Proven effective in information retrieval research (Cormack et al., 2009)
        """
        # Build chunk_id → Chunk mapping and RRF scores
        chunk_map: dict[str, Chunk] = {}
        rrf_scores: dict[str, float] = {}

        # Score dense results
        dense_weight = settings.retrieval.dense_weight
        for rank, (chunk, _) in enumerate(dense_results, start=1):
            cid = chunk.chunk_id
            chunk_map[cid] = chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0) + dense_weight / (k + rank)

        # Score sparse results
        bm25_weight = settings.retrieval.bm25_weight
        for rank, (chunk, _) in enumerate(sparse_results, start=1):
            cid = chunk.chunk_id
            chunk_map[cid] = chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0) + bm25_weight / (k + rank)

        # Sort by RRF score
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

        return [(chunk_map[cid], rrf_scores[cid]) for cid in sorted_ids]

    def dense_only(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Dense-only retrieval (for comparison/evaluation)."""
        results = self.vector_store.search(query, top_k=top_k)
        return [
            RetrievalResult(chunk=c, score=s, retrieval_method="dense", rank=i + 1)
            for i, (c, s) in enumerate(results)
        ]

    def sparse_only(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Sparse-only retrieval (for comparison/evaluation)."""
        if not self._bm25_built:
            self.build_index()
        results = self.bm25.search(query, top_k=top_k)
        return [
            RetrievalResult(chunk=c, score=s, retrieval_method="sparse", rank=i + 1)
            for i, (c, s) in enumerate(results)
        ]
