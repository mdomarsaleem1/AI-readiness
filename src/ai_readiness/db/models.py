"""
Data models for database schema metadata.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass
class ColumnMetadata:
    """Metadata for a database column."""

    name: str
    data_type: str
    table_name: str
    schema_name: str = "public"
    is_nullable: bool = True
    is_primary_key: bool = False
    is_foreign_key: bool = False
    default_value: Optional[str] = None
    max_length: Optional[int] = None
    numeric_precision: Optional[int] = None
    numeric_scale: Optional[int] = None
    comment: Optional[str] = None

    # AI-generated labels
    ai_label: Optional[str] = None
    ai_description: Optional[str] = None
    ai_semantic_type: Optional[str] = None  # e.g., "email", "phone", "date", "currency"
    ai_pii_classification: Optional[str] = None  # e.g., "none", "low", "medium", "high"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "data_type": self.data_type,
            "table_name": self.table_name,
            "schema_name": self.schema_name,
            "is_nullable": self.is_nullable,
            "is_primary_key": self.is_primary_key,
            "is_foreign_key": self.is_foreign_key,
            "default_value": self.default_value,
            "max_length": self.max_length,
            "numeric_precision": self.numeric_precision,
            "numeric_scale": self.numeric_scale,
            "comment": self.comment,
            "ai_label": self.ai_label,
            "ai_description": self.ai_description,
            "ai_semantic_type": self.ai_semantic_type,
            "ai_pii_classification": self.ai_pii_classification,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColumnMetadata":
        """Create from dictionary."""
        return cls(**data)


@dataclass
class RelationshipMetadata:
    """Metadata for a database relationship (foreign key)."""

    name: str
    source_table: str
    source_column: str
    target_table: str
    target_column: str
    source_schema: str = "public"
    target_schema: str = "public"
    relationship_type: str = "many-to-one"  # one-to-one, one-to-many, many-to-one, many-to-many

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "source_table": self.source_table,
            "source_column": self.source_column,
            "target_table": self.target_table,
            "target_column": self.target_column,
            "source_schema": self.source_schema,
            "target_schema": self.target_schema,
            "relationship_type": self.relationship_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RelationshipMetadata":
        """Create from dictionary."""
        return cls(**data)


@dataclass
class TableMetadata:
    """Metadata for a database table."""

    name: str
    schema_name: str = "public"
    table_type: str = "BASE TABLE"  # BASE TABLE, VIEW, MATERIALIZED VIEW
    columns: list[ColumnMetadata] = field(default_factory=list)
    primary_keys: list[str] = field(default_factory=list)
    row_count: Optional[int] = None
    size_bytes: Optional[int] = None
    comment: Optional[str] = None
    created_at: Optional[datetime] = None

    # AI-generated labels
    ai_label: Optional[str] = None
    ai_description: Optional[str] = None
    ai_domain: Optional[str] = None  # e.g., "customer", "order", "product", "finance"
    ai_data_classification: Optional[str] = None  # e.g., "public", "internal", "confidential"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "schema_name": self.schema_name,
            "table_type": self.table_type,
            "columns": [col.to_dict() for col in self.columns],
            "primary_keys": self.primary_keys,
            "row_count": self.row_count,
            "size_bytes": self.size_bytes,
            "comment": self.comment,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "ai_label": self.ai_label,
            "ai_description": self.ai_description,
            "ai_domain": self.ai_domain,
            "ai_data_classification": self.ai_data_classification,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TableMetadata":
        """Create from dictionary."""
        columns_data = data.pop("columns", [])
        if data.get("created_at"):
            data["created_at"] = datetime.fromisoformat(data["created_at"])
        instance = cls(**data)
        instance.columns = [ColumnMetadata.from_dict(c) for c in columns_data]
        return instance


@dataclass
class DatabaseSchema:
    """Complete database schema metadata."""

    database_name: str
    database_type: str  # postgresql, mysql, sqlite, mssql
    tables: list[TableMetadata] = field(default_factory=list)
    relationships: list[RelationshipMetadata] = field(default_factory=list)
    extracted_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "database_name": self.database_name,
            "database_type": self.database_type,
            "tables": [table.to_dict() for table in self.tables],
            "relationships": [rel.to_dict() for rel in self.relationships],
            "extracted_at": self.extracted_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatabaseSchema":
        """Create from dictionary."""
        tables_data = data.pop("tables", [])
        relationships_data = data.pop("relationships", [])
        data["extracted_at"] = datetime.fromisoformat(data["extracted_at"])
        instance = cls(**data)
        instance.tables = [TableMetadata.from_dict(t) for t in tables_data]
        instance.relationships = [RelationshipMetadata.from_dict(r) for r in relationships_data]
        return instance

    def get_table(self, name: str, schema: str = "public") -> Optional[TableMetadata]:
        """Get table by name and schema."""
        for table in self.tables:
            if table.name == name and table.schema_name == schema:
                return table
        return None

    def get_all_columns(self) -> list[ColumnMetadata]:
        """Get all columns from all tables."""
        columns = []
        for table in self.tables:
            columns.extend(table.columns)
        return columns
