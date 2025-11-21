"""
Configuration management for AI Readiness application.

Uses pydantic-settings for environment variable loading and validation.
"""

import os
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """Database connection settings."""

    model_config = SettingsConfigDict(
        env_prefix="DB_",
        env_file=".env",
        extra="ignore"
    )

    type: str = Field(default="postgresql", description="Database type: postgresql, mysql, sqlite, mssql")
    host: str = Field(default="localhost", description="Database host")
    port: int = Field(default=5432, description="Database port")
    name: str = Field(default="", description="Database name")
    user: str = Field(default="", description="Database user")
    password: str = Field(default="", description="Database password")

    @property
    def connection_string(self) -> str:
        """Generate SQLAlchemy connection string."""
        if self.type == "sqlite":
            return f"sqlite:///{self.name}"
        elif self.type == "postgresql":
            return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"
        elif self.type == "mysql":
            return f"mysql+pymysql://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"
        elif self.type == "mssql":
            return f"mssql+pyodbc://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}?driver=ODBC+Driver+17+for+SQL+Server"
        else:
            raise ValueError(f"Unsupported database type: {self.type}")


class GeminiSettings(BaseSettings):
    """Google Gemini AI settings."""

    model_config = SettingsConfigDict(
        env_prefix="GEMINI_",
        env_file=".env",
        extra="ignore"
    )

    api_key: str = Field(default="", description="Gemini API key")
    model_name: str = Field(default="gemini-pro", description="Gemini model name")
    embedding_model: str = Field(default="models/embedding-001", description="Embedding model name")
    temperature: float = Field(default=0.3, ge=0.0, le=1.0, description="Temperature for generation")
    max_output_tokens: int = Field(default=2048, description="Maximum output tokens")


class EmbeddingSettings(BaseSettings):
    """FAISS embedding store settings."""

    model_config = SettingsConfigDict(
        env_prefix="EMBEDDING_",
        env_file=".env",
        extra="ignore"
    )

    dimension: int = Field(default=768, description="Embedding dimension")
    index_type: str = Field(default="Flat", description="FAISS index type: Flat, IVF, HNSW")
    index_path: Path = Field(default=Path("data/embeddings/faiss.index"), description="Path to save FAISS index")
    metadata_path: Path = Field(default=Path("data/embeddings/metadata.json"), description="Path to save metadata")
    chunk_size: int = Field(default=1000, description="Text chunk size for embedding")
    chunk_overlap: int = Field(default=200, description="Overlap between chunks")


class ScraperSettings(BaseSettings):
    """Code scraper settings."""

    model_config = SettingsConfigDict(
        env_prefix="SCRAPER_",
        env_file=".env",
        extra="ignore"
    )

    file_extensions: list[str] = Field(
        default=[".py", ".sql", ".java", ".js", ".ts", ".go", ".rs", ".scala"],
        description="File extensions to scrape"
    )
    exclude_dirs: list[str] = Field(
        default=["node_modules", ".git", "__pycache__", "venv", ".venv", "build", "dist"],
        description="Directories to exclude"
    )
    max_file_size_kb: int = Field(default=500, description="Maximum file size in KB")
    include_comments: bool = Field(default=True, description="Include comments in scraped code")


class OutputSettings(BaseSettings):
    """Output configuration settings."""

    model_config = SettingsConfigDict(
        env_prefix="OUTPUT_",
        env_file=".env",
        extra="ignore"
    )

    format: str = Field(default="json", description="Output format: json, yaml, csv")
    output_dir: Path = Field(default=Path("output"), description="Output directory")
    include_lineage_graph: bool = Field(default=True, description="Generate lineage graph visualization")
    include_metadata: bool = Field(default=True, description="Include full metadata in output")


class Settings(BaseSettings):
    """Main application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )

    # Sub-settings
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    gemini: GeminiSettings = Field(default_factory=GeminiSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    scraper: ScraperSettings = Field(default_factory=ScraperSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)

    # General settings
    log_level: str = Field(default="INFO", description="Logging level")
    batch_size: int = Field(default=10, description="Batch size for processing")

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "Settings":
        """Load settings from YAML configuration file."""
        import yaml

        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path) as f:
            config_data = yaml.safe_load(f)

        return cls(**config_data)


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()
