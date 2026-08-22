from src.ingestion.embeddings import OpenAIEmbeddingService


def test_embedding_service_uses_llamaindex_openai_embedding(mocker) -> None:
    embedding_model = mocker.Mock()
    embedding_model.get_text_embedding_batch.return_value = [[0.1, 0.2]]
    openai_embedding = mocker.patch(
        "src.ingestion.embeddings.OpenAIEmbedding",
        return_value=embedding_model,
    )
    mocker.patch(
        "src.ingestion.embeddings.load_settings",
        return_value=mocker.Mock(
            embedding_model="text-embedding-3-small",
            openai_api_key="test-api-key",
            openai_base_url="https://example.test/v1",
        ),
    )

    service = OpenAIEmbeddingService()
    embeddings = service.embed_texts(["hello"])

    openai_embedding.assert_called_once_with(
        model="text-embedding-3-small",
        api_key="test-api-key",
        api_base="https://example.test/v1",
    )
    embedding_model.get_text_embedding_batch.assert_called_once_with(["hello"])
    assert embeddings == [[0.1, 0.2]]


def test_embedding_service_skips_client_call_for_empty_input(mocker) -> None:
    embedding_model = mocker.Mock()
    mocker.patch(
        "src.ingestion.embeddings.OpenAIEmbedding",
        return_value=embedding_model,
    )
    mocker.patch(
        "src.ingestion.embeddings.load_settings",
        return_value=mocker.Mock(
            embedding_model="text-embedding-3-small",
            openai_api_key="test-api-key",
            openai_base_url="https://example.test/v1",
        ),
    )

    service = OpenAIEmbeddingService()
    embeddings = service.embed_texts([])

    embedding_model.get_text_embedding_batch.assert_not_called()
    assert embeddings == []
