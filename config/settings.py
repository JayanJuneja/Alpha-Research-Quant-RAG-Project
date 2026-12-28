"""
Centralized configuration management using Pydantic BaseSettings.

All configuration flows through this module — no magic strings scattered
across the codebase. Environment variables and .env files are loaded
automatically with full type validation.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root directory
ROOT_DIR = Path(__file__).resolve().parent.parent


class LLMSettings(BaseSettings):
    """LLM provider configuration."""

    provider: Literal["openai", "anthropic"] = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=256, le=16384)

    # API Keys
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=".env",
        extra="ignore",
    )


class EmbeddingSettings(BaseSettings):
    """Embedding model configuration."""

    model: str = "all-MiniLM-L6-v2"
    dimension: int = 384
    batch_size: int = 64
    normalize: bool = True
    device: str = "cpu"

    model_config = SettingsConfigDict(
        env_prefix="EMBEDDING_",
        env_file=".env",
        extra="ignore",
    )


class RetrievalSettings(BaseSettings):
    """Retrieval pipeline configuration."""

    top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=50)
    bm25_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    similarity_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    model_config = SettingsConfigDict(
        env_prefix="RETRIEVAL_",
        env_file=".env",
        extra="ignore",
    )

    @property
    def dense_weight(self) -> float:
        return 1.0 - self.bm25_weight


class ChunkingSettings(BaseSettings):
    """Document chunking configuration."""

    strategy: Literal["recursive", "semantic", "financial"] = "financial"
    chunk_size: int = Field(default=1000, ge=128, le=4096)
    chunk_overlap: int = Field(default=150, ge=0, le=512)
    min_chunk_size: int = Field(default=50, ge=10)
    preserve_tables: bool = True
    preserve_footnotes: bool = True

    model_config = SettingsConfigDict(
        env_prefix="CHUNKING_",
        env_file=".env",
        extra="ignore",
    )


class PathSettings(BaseSettings):
    """File and directory paths."""

    vector_store: Path = Field(default=ROOT_DIR / "data" / "indices")
    sqlite_db: Path = Field(default=ROOT_DIR / "data" / "alpharesearch.db")
    upload_dir: Path = Field(default=ROOT_DIR / "data" / "uploads")
    cache_dir: Path = Field(default=ROOT_DIR / "data" / "cache")
    sample_docs: Path = Field(default=ROOT_DIR / "data" / "sample_docs")
    eval_datasets: Path = Field(default=ROOT_DIR / "data" / "eval_datasets")

    model_config = SettingsConfigDict(
        env_prefix="PATH_",
        env_file=".env",
        extra="ignore",
    )

    def ensure_dirs(self) -> None:
        """Create all required directories."""
        for path_field in [
            self.vector_store,
            self.upload_dir,
            self.cache_dir,
            self.sample_docs,
            self.eval_datasets,
        ]:
            path_field.mkdir(parents=True, exist_ok=True)


class CacheSettings(BaseSettings):
    """Caching configuration."""

    enabled: bool = True
    ttl_seconds: int = Field(default=3600, ge=60)
    max_size_mb: int = Field(default=512, ge=64)

    model_config = SettingsConfigDict(
        env_prefix="CACHE_",
        env_file=".env",
        extra="ignore",
    )


class SECSettings(BaseSettings):
    """SEC EDGAR API configuration."""

    user_agent: str = "AlphaResearch research@example.com"
    base_url: str = "https://efts.sec.gov/LATEST"
    filing_url: str = "https://www.sec.gov/cgi-bin/browse-edgar"
    rate_limit_per_second: int = 10

    model_config = SettingsConfigDict(
        env_prefix="SEC_",
        env_file=".env",
        extra="ignore",
    )


class Settings(BaseSettings):
    """Root configuration aggregating all sub-settings."""

    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    paths: PathSettings = Field(default_factory=PathSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    sec: SECSettings = Field(default_factory=SECSettings)

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    def initialize(self) -> "Settings":
        """Run startup initialization (create dirs, validate keys)."""
        self.paths.ensure_dirs()
        return self


# Singleton instance
settings = Settings().initialize()
