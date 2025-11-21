"""
Data models for code scraping.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


@dataclass
class CodeChunk:
    """A chunk of code from a file, used for embedding."""

    content: str
    file_path: str
    start_line: int
    end_line: int
    chunk_index: int
    language: str = "unknown"
    chunk_type: str = "code"  # code, comment, docstring, sql

    # Metadata for context
    function_name: Optional[str] = None
    class_name: Optional[str] = None
    module_name: Optional[str] = None

    # Embedding reference
    embedding_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "chunk_index": self.chunk_index,
            "language": self.language,
            "chunk_type": self.chunk_type,
            "function_name": self.function_name,
            "class_name": self.class_name,
            "module_name": self.module_name,
            "embedding_id": self.embedding_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CodeChunk":
        """Create from dictionary."""
        return cls(**data)


@dataclass
class CodeFile:
    """Metadata and content of a code file."""

    path: str
    content: str
    language: str
    size_bytes: int
    line_count: int
    last_modified: datetime
    relative_path: str = ""

    # Parsed metadata
    imports: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    sql_queries: list[str] = field(default_factory=list)
    table_references: list[str] = field(default_factory=list)

    # Chunks for embedding
    chunks: list[CodeChunk] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "path": self.path,
            "content": self.content,
            "language": self.language,
            "size_bytes": self.size_bytes,
            "line_count": self.line_count,
            "last_modified": self.last_modified.isoformat(),
            "relative_path": self.relative_path,
            "imports": self.imports,
            "functions": self.functions,
            "classes": self.classes,
            "sql_queries": self.sql_queries,
            "table_references": self.table_references,
            "chunks": [c.to_dict() for c in self.chunks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CodeFile":
        """Create from dictionary."""
        chunks_data = data.pop("chunks", [])
        data["last_modified"] = datetime.fromisoformat(data["last_modified"])
        instance = cls(**data)
        instance.chunks = [CodeChunk.from_dict(c) for c in chunks_data]
        return instance


@dataclass
class ScrapedCodebase:
    """Complete scraped codebase metadata."""

    root_path: str
    name: str
    files: list[CodeFile] = field(default_factory=list)
    total_files: int = 0
    total_lines: int = 0
    total_size_bytes: int = 0
    languages: dict[str, int] = field(default_factory=dict)  # language -> file count
    scraped_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "root_path": self.root_path,
            "name": self.name,
            "files": [f.to_dict() for f in self.files],
            "total_files": self.total_files,
            "total_lines": self.total_lines,
            "total_size_bytes": self.total_size_bytes,
            "languages": self.languages,
            "scraped_at": self.scraped_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScrapedCodebase":
        """Create from dictionary."""
        files_data = data.pop("files", [])
        data["scraped_at"] = datetime.fromisoformat(data["scraped_at"])
        instance = cls(**data)
        instance.files = [CodeFile.from_dict(f) for f in files_data]
        return instance

    def get_all_chunks(self) -> list[CodeChunk]:
        """Get all code chunks from all files."""
        chunks = []
        for file in self.files:
            chunks.extend(file.chunks)
        return chunks

    def get_files_by_language(self, language: str) -> list[CodeFile]:
        """Get files filtered by language."""
        return [f for f in self.files if f.language == language]

    def get_table_references(self) -> list[tuple[str, str]]:
        """Get all table references with their source file."""
        references = []
        for file in self.files:
            for table in file.table_references:
                references.append((table, file.path))
        return references
