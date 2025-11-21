"""
Database module for extracting schema metadata.

Provides helper queries to get tables, columns, and relationships from various databases.
"""

from .schema_extractor import SchemaExtractor
from .models import TableMetadata, ColumnMetadata, RelationshipMetadata, DatabaseSchema

__all__ = [
    "SchemaExtractor",
    "TableMetadata",
    "ColumnMetadata",
    "RelationshipMetadata",
    "DatabaseSchema",
]
