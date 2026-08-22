"""LLM query rewriting for optional retrieval enhancement."""

import logging

from src.recommendation.llm import CompletionLlm

logger = logging.getLogger(__name__)


class QueryRewriter:
    """Rewrite a user query into a retrieval-focused query."""

    def __init__(self, llm: CompletionLlm | None, max_query_chars: int = 300) -> None:
        """Initialize the query rewriter.

        Args:
            llm: Provider-agnostic LLM object with a `complete` method.
            max_query_chars: Maximum accepted rewritten query length.
        """
        self.llm = llm
        self.max_query_chars = max_query_chars

    def rewrite(self, query: str) -> str:
        """Rewrite a query for semantic retrieval.

        Args:
            query: Original user query.

        Returns:
            Rewritten query, or the original query when rewriting is unavailable.
        """
        original_query = query.strip()
        if not original_query or self.llm is None:
            return original_query

        try:
            prompt = (
                "Rewrite the user query for semantic search over personal notes "
                "and files. Preserve the user's intent. Add useful synonyms or "
                "domain terms only when helpful. Do not answer the query. Do not "
                "add filters. Return only the rewritten query as plain text.\n\n"
                f"User query: {original_query}"
            )
            response = self.llm.complete(prompt)
        except Exception as exc:
            logger.warning(f"Query rewrite failed: {exc}")
            return original_query

        text = getattr(response, "text", None)
        response_text = text if isinstance(text, str) else str(response)
        rewritten_query = response_text.strip().strip('"')
        if not rewritten_query:
            return original_query
        if len(rewritten_query) > self.max_query_chars:
            return original_query
        return rewritten_query
