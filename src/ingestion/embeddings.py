"""Embedding generation for ingestion."""

from llama_index.embeddings.openai import OpenAIEmbedding

from src.config import load_settings


class OpenAIEmbeddingService:
    """OpenAI-backed embedding service."""

    def __init__(self, model: str | None = None) -> None:
        """Initialize the embedding client.

        Args:
            model: Optional OpenAI embedding model name override.
        """
        settings = load_settings()
        self.model = model or settings.embedding_model
        self.client = OpenAIEmbedding(
            model=self.model,
            api_key=settings.openai_api_key,
            api_base=settings.openai_base_url,
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts with OpenAI.

        Args:
            texts: Text values to embed.

        Returns:
            One embedding vector per input text.
        """
        if not texts:
            return []
        return self.client.get_text_embedding_batch(texts)
