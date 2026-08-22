from pathlib import Path

from src.config import load_settings


def test_load_settings_reads_dotenv_file(tmp_path, mocker) -> None:
    dotenv_path = tmp_path / ".env"
    mocker.patch("src.config.find_dotenv", return_value=str(dotenv_path))
    mocker.patch.dict("os.environ", {}, clear=True)
    dotenv_path.write_text(
        "\n".join(
            [
                "CHROMA_DB_DIR=tmp_chroma",
                "CHROMA_COLLECTION=dotenv_collection",
                "OPENAI_API_KEY=test-api-key",
                "OPENAI_EMBEDDING_MODEL=text-embedding-3-large",
                "OPENAI_LLM_MODEL=gpt-5.4-mini",
                "OPENAI_VISION_MODEL=gpt-5.4-mini",
                "OPENAI_BASE_URL=https://example.test/v1",
                "USE_PDF_VISION=true",
                "DATA_DIR=tmp_data",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings()

    assert settings.chroma_db_dir == Path("tmp_chroma")
    assert settings.chroma_collection == "dotenv_collection"
    assert settings.openai_api_key == "test-api-key"
    assert settings.embedding_model == "text-embedding-3-large"
    assert settings.llm_model == "gpt-5.4-mini"
    assert settings.vision_model == "gpt-5.4-mini"
    assert settings.openai_base_url == "https://example.test/v1"
    assert settings.use_pdf_vision is True
    assert settings.data_dir == Path("tmp_data")


def test_load_settings_defaults_to_low_cost_openai_vision_model(mocker) -> None:
    mocker.patch("src.config.find_dotenv", return_value="")
    mocker.patch.dict("os.environ", {}, clear=True)

    settings = load_settings()

    assert settings.llm_model == "gpt-5.4-nano"
    assert settings.vision_model == "gpt-5.4-nano"
    assert settings.openai_base_url == "https://api.openai.com/v1"
    assert settings.use_pdf_vision is False


def test_load_settings_reads_false_pdf_vision_toggle(tmp_path, mocker) -> None:
    dotenv_path = tmp_path / ".env"
    mocker.patch("src.config.find_dotenv", return_value=str(dotenv_path))
    mocker.patch.dict("os.environ", {}, clear=True)
    dotenv_path.write_text("USE_PDF_VISION=false", encoding="utf-8")

    settings = load_settings()

    assert settings.use_pdf_vision is False
