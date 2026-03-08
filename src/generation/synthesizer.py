"""
Response synthesis: the final stage of the RAG pipeline.

Takes retrieved chunks + query → produces grounded, cited answers.
Includes conversational memory for follow-up questions.
"""

from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

from config.logging_config import get_logger
from config.prompts import (
    CONDENSE_QUESTION_PROMPT,
    QUERY_PROMPT_COMPARISON,
    QUERY_PROMPT_METRIC,
    QUERY_PROMPT_TEMPLATE,
    SYSTEM_PROMPT_FINANCE_QA,
)
from config.settings import settings
from src.generation.llm_client import BaseLLMClient, get_llm_client
from src.retrieval.hybrid_retriever import RetrievalResult

logger = get_logger(__name__)


@dataclass
class Citation:
    """A source citation for a generated response."""

    source_title: str
    section: str = ""
    page: int | None = None
    chunk_id: str = ""
    relevance_score: float = 0.0
    excerpt: str = ""

    def format(self, index: int) -> str:
        """Format citation for display."""
        parts = [f"[{index}] {self.source_title}"]
        if self.section:
            parts.append(f"§ {self.section}")
        if self.page:
            parts.append(f"p. {self.page}")
        return " → ".join(parts)


@dataclass
class RAGResponse:
    """Complete RAG response with answer, citations, and metadata."""

    answer: str
    citations: list[Citation]
    query: str
    retrieval_results: list[RetrievalResult]
    model: str = ""
    token_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_citations(self) -> bool:
        return len(self.citations) > 0

    @property
    def source_count(self) -> int:
        return len({c.source_title for c in self.citations})

    def format_citations(self) -> str:
        """Format all citations as a numbered list."""
        if not self.citations:
            return ""
        lines = ["\n\n---\n**Sources:**"]
        seen = set()
        for i, cite in enumerate(self.citations, 1):
            key = f"{cite.source_title}:{cite.section}:{cite.page}"
            if key not in seen:
                seen.add(key)
                lines.append(cite.format(i))
        return "\n".join(lines)

    def full_response(self) -> str:
        """Answer with citations appended."""
        return self.answer + self.format_citations()


class ConversationMemory:
    """
    Sliding-window conversation memory for follow-up questions.

    Keeps the last N exchanges to provide context for follow-ups like:
    "What about their revenue?" (after asking about a specific company)
    """

    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self.history: list[dict[str, str]] = []

    def add_exchange(self, query: str, response: str) -> None:
        """Add a Q&A exchange to memory."""
        self.history.append({"query": query, "response": response[:500]})
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns :]

    def get_context(self) -> str:
        """Format conversation history for prompt injection."""
        if not self.history:
            return "No previous conversation."
        lines = []
        for exchange in self.history:
            lines.append(f"User: {exchange['query']}")
            lines.append(f"Assistant: {exchange['response']}")
        return "\n".join(lines)

    def clear(self) -> None:
        """Clear conversation history."""
        self.history = []


class ResponseSynthesizer:
    """
    The complete RAG response generation pipeline.

    1. Condenses follow-up questions using conversation memory
    2. Formats retrieved context with source attribution
    3. Selects appropriate prompt template (general/comparison/metric)
    4. Generates grounded response via LLM
    5. Extracts and formats citations
    """

    def __init__(self, llm_client: BaseLLMClient | None = None):
        self.llm = llm_client or get_llm_client()
        self.memory = ConversationMemory()

    def generate(
        self,
        query: str,
        retrieval_results: list[RetrievalResult],
        stream: bool = False,
    ) -> RAGResponse | Generator[str, None, None]:
        """
        Generate a grounded response from retrieved context.

        Args:
            query: User's question.
            retrieval_results: Retrieved chunks with scores.
            stream: If True, returns a generator for streaming.

        Returns:
            RAGResponse with answer and citations, or stream generator.
        """
        if not retrieval_results:
            return RAGResponse(
                answer="I don't have any documents loaded to answer this question. "
                "Please upload financial documents or search SEC EDGAR filings first.",
                citations=[],
                query=query,
                retrieval_results=[],
            )

        # 1. Condense follow-up questions
        standalone_query = self._condense_query(query)

        # 2. Build context from retrieved chunks
        context = self._build_context(retrieval_results)

        # 3. Select prompt template
        prompt = self._select_prompt(standalone_query, context)

        # 4. Build messages
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_FINANCE_QA},
            {"role": "user", "content": prompt},
        ]

        # 5. Generate
        if stream:
            return self._stream_response(messages, query, retrieval_results)

        answer = self.llm.generate(messages)

        # 6. Build citations
        citations = self._extract_citations(retrieval_results)

        # 7. Update memory
        self.memory.add_exchange(query, answer)

        return RAGResponse(
            answer=answer,
            citations=citations,
            query=query,
            retrieval_results=retrieval_results,
            model=settings.llm.model,
        )

    def _stream_response(
        self,
        messages: list[dict],
        query: str,
        retrieval_results: list[RetrievalResult],
    ) -> Generator[str, None, None]:
        """Stream the response token by token."""
        full_response = []
        for token in self.llm.generate_stream(messages):
            full_response.append(token)
            yield token

        # Update memory after stream completes
        self.memory.add_exchange(query, "".join(full_response))

    def _condense_query(self, query: str) -> str:
        """Condense a follow-up question into a standalone query."""
        if not self.memory.history:
            return query

        prompt = CONDENSE_QUESTION_PROMPT.format(
            chat_history=self.memory.get_context(),
            question=query,
        )

        messages = [{"role": "user", "content": prompt}]

        try:
            condensed = self.llm.generate(messages, max_tokens=256)
            logger.info(f"Condensed query: '{query}' → '{condensed}'")
            return condensed
        except Exception as e:
            logger.warning(f"Query condensation failed: {e}. Using original.")
            return query

    def _build_context(self, results: list[RetrievalResult]) -> str:
        """Format retrieved chunks into context with source labels."""
        context_parts = []
        for i, result in enumerate(results, 1):
            chunk = result.chunk
            source_label = (
                f"[Source {i}: {chunk.document_title}"
                f"{' → ' + chunk.section_title if chunk.section_title else ''}"
                f"{' (p.' + str(chunk.page_number) + ')' if chunk.page_number else ''}]"
            )
            context_parts.append(f"{source_label}\n{chunk.content}")

        return "\n\n---\n\n".join(context_parts)

    def _select_prompt(self, query: str, context: str) -> str:
        """Select the best prompt template based on query type."""
        query_lower = query.lower()

        # Comparison queries
        comparison_words = ["compare", "versus", "vs", "difference", "between"]
        if any(word in query_lower for word in comparison_words):
            return QUERY_PROMPT_COMPARISON.format(context=context, question=query)

        # Metric/quantitative queries
        metric_words = [
            "revenue",
            "income",
            "ebitda",
            "margin",
            "eps",
            "ratio",
            "growth",
            "how much",
            "what was the",
            "calculate",
        ]
        if any(word in query_lower for word in metric_words):
            return QUERY_PROMPT_METRIC.format(context=context, question=query)

        # Default general Q&A
        return QUERY_PROMPT_TEMPLATE.format(
            context=context,
            chat_history=self.memory.get_context(),
            question=query,
        )

    def _extract_citations(self, results: list[RetrievalResult]) -> list[Citation]:
        """Build citation objects from retrieval results."""
        citations = []
        seen_sources = set()

        for result in results:
            chunk = result.chunk
            source_key = f"{chunk.document_title}:{chunk.section_title}:{chunk.page_number}"

            if source_key in seen_sources:
                continue
            seen_sources.add(source_key)

            citations.append(
                Citation(
                    source_title=chunk.document_title,
                    section=chunk.section_title,
                    page=chunk.page_number,
                    chunk_id=chunk.chunk_id,
                    relevance_score=result.score,
                    excerpt=chunk.content[:150] + "...",
                )
            )

        return citations

    def reset_memory(self) -> None:
        """Clear conversation memory."""
        self.memory.clear()
