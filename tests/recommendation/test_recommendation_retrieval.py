from src.recommendation.retrieval import retrieve_relevant_chunks


class FakeEmbeddingService:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        assert texts == ["vector databases"]
        return [[0.1, 0.2, 0.3]]


class FakeVectorStore:
    def query_similar(
        self,
        embedding: list[float],
        top_k: int,
        similarity_threshold: float | None = None,
    ):
        assert embedding == [0.1, 0.2, 0.3]
        assert top_k == 2
        assert similarity_threshold == 0.5
        return ["chunk-a", "chunk-b"]


def test_retrieve_relevant_chunks_embeds_query_and_searches_store() -> None:
    chunks = retrieve_relevant_chunks(
        "vector databases",
        embedding_service=FakeEmbeddingService(),
        vector_store=FakeVectorStore(),
        top_k=2,
        similarity_threshold=0.5,
    )

    assert chunks == ["chunk-a", "chunk-b"]
