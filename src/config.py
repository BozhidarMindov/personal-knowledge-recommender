"""Application configuration."""

from dataclasses import dataclass
from os import getenv
from pathlib import Path

from dotenv import find_dotenv, load_dotenv


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables.

    Attributes:
        chroma_db_dir: Local directory used for ChromaDB persistence.
        chroma_collection: ChromaDB collection name for indexed knowledge.
        openai_api_key: API key used by OpenAI clients.
        embedding_model: OpenAI embedding model used during indexing.
        llm_model: OpenAI chat model used by the recommendation explainer.
        vision_model: OpenAI vision model used for PDF picture descriptions.
        openai_base_url: Base URL for OpenAI-compatible API requests.
        use_pdf_vision: Whether to describe PDF pictures with OpenAI vision.
        data_dir: Local directory used for uploaded and demo documents.
    """

    chroma_db_dir: Path = Path("chroma_db")
    chroma_collection: str = "personal_knowledge"
    openai_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-5.4-nano"
    vision_model: str = "gpt-5.4-nano"
    openai_base_url: str = "https://api.openai.com/v1"
    use_pdf_vision: bool = False
    data_dir: Path = Path("data")


def load_settings() -> Settings:
    """Load application settings from environment variables and `.env`.

    Returns:
        Application settings with defaults for optional values.
    """
    load_environment()
    return Settings(
        chroma_db_dir=Path(getenv("CHROMA_DB_DIR", "chroma_db")),
        chroma_collection=getenv("CHROMA_COLLECTION", "personal_knowledge"),
        openai_api_key=getenv("OPENAI_API_KEY"),
        embedding_model=getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        llm_model=getenv("OPENAI_LLM_MODEL", "gpt-5.4-nano"),
        vision_model=getenv("OPENAI_VISION_MODEL", "gpt-5.4-nano"),
        openai_base_url=getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        use_pdf_vision=env_flag("USE_PDF_VISION", default=False),
        data_dir=Path(getenv("DATA_DIR", "data")),
    )


def load_environment() -> None:
    """Load environment variables from a local `.env` file if one exists."""
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path)


def env_flag(name: str, default: bool) -> bool:
    """Read a boolean environment flag.

    Args:
        name: Environment variable name.
        default: Value to use when the variable is unset.

    Returns:
        `True` for `1`, `true`, `yes`, or `on`; `False` for all other values.
    """
    value = getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
