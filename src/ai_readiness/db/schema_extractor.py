"""
Schema extractor for various database types.

Provides helper queries to extract tables, columns, and relationships from databases.
"""

import logging
from typing import Optional

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from .models import (
    ColumnMetadata,
    DatabaseSchema,
    RelationshipMetadata,
    TableMetadata,
)

logger = logging.getLogger(__name__)


class SchemaExtractor:
    """Extract schema metadata from various database types."""

    # Database-specific queries for additional metadata
    QUERIES = {
        "postgresql": {
            "table_comment": """
                SELECT obj_description(c.oid) as comment
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.relname = :table_name AND n.nspname = :schema_name
            """,
            "column_comment": """
                SELECT col_description(c.oid, a.attnum) as comment
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                JOIN pg_attribute a ON a.attrelid = c.oid
                WHERE c.relname = :table_name
                  AND n.nspname = :schema_name
                  AND a.attname = :column_name
            """,
            "table_size": """
                SELECT pg_total_relation_size(quote_ident(:schema_name) || '.' || quote_ident(:table_name)) as size_bytes
            """,
            "row_count": """
                SELECT reltuples::bigint as row_count
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.relname = :table_name AND n.nspname = :schema_name
            """,
        },
        "mysql": {
            "table_comment": """
                SELECT TABLE_COMMENT as comment
                FROM information_schema.TABLES
                WHERE TABLE_SCHEMA = :schema_name AND TABLE_NAME = :table_name
            """,
            "column_comment": """
                SELECT COLUMN_COMMENT as comment
                FROM information_schema.COLUMNS
                WHERE TABLE_SCHEMA = :schema_name
                  AND TABLE_NAME = :table_name
                  AND COLUMN_NAME = :column_name
            """,
            "table_size": """
                SELECT (DATA_LENGTH + INDEX_LENGTH) as size_bytes
                FROM information_schema.TABLES
                WHERE TABLE_SCHEMA = :schema_name AND TABLE_NAME = :table_name
            """,
            "row_count": """
                SELECT TABLE_ROWS as row_count
                FROM information_schema.TABLES
                WHERE TABLE_SCHEMA = :schema_name AND TABLE_NAME = :table_name
            """,
        },
    }

    def __init__(self, connection_string: str):
        """Initialize schema extractor with database connection."""
        self.connection_string = connection_string
        self.engine: Engine = create_engine(connection_string)
        self.db_type = self._detect_db_type()

    def _detect_db_type(self) -> str:
        """Detect database type from connection string."""
        if "postgresql" in self.connection_string:
            return "postgresql"
        elif "mysql" in self.connection_string:
            return "mysql"
        elif "sqlite" in self.connection_string:
            return "sqlite"
        elif "mssql" in self.connection_string:
            return "mssql"
        else:
            return "unknown"

    def extract_schema(
        self,
        schemas: Optional[list[str]] = None,
        include_views: bool = True,
        include_stats: bool = True,
    ) -> DatabaseSchema:
        """
        Extract complete database schema metadata.

        Args:
            schemas: List of schemas to extract. If None, extracts from all schemas.
            include_views: Include views in extraction.
            include_stats: Include row counts and size statistics.

        Returns:
            DatabaseSchema object with all metadata.
        """
        inspector = inspect(self.engine)
        database_schema = DatabaseSchema(
            database_name=self._get_database_name(),
            database_type=self.db_type,
        )

        # Get schemas to process
        if schemas is None:
            schemas = inspector.get_schema_names()
            # Filter out system schemas
            schemas = [s for s in schemas if s not in ("information_schema", "pg_catalog", "sys")]

        logger.info(f"Extracting schema from {len(schemas)} schema(s): {schemas}")

        for schema_name in schemas:
            # Extract tables
            tables = self._extract_tables(
                inspector,
                schema_name,
                include_views=include_views,
                include_stats=include_stats,
            )
            database_schema.tables.extend(tables)

            # Extract relationships
            relationships = self._extract_relationships(inspector, schema_name)
            database_schema.relationships.extend(relationships)

        logger.info(
            f"Extracted {len(database_schema.tables)} tables and "
            f"{len(database_schema.relationships)} relationships"
        )

        return database_schema

    def _get_database_name(self) -> str:
        """Get database name from connection."""
        with self.engine.connect() as conn:
            if self.db_type == "postgresql":
                result = conn.execute(text("SELECT current_database()"))
                return result.scalar() or "unknown"
            elif self.db_type == "mysql":
                result = conn.execute(text("SELECT DATABASE()"))
                return result.scalar() or "unknown"
            elif self.db_type == "sqlite":
                return self.connection_string.split("/")[-1].replace(".db", "")
            else:
                return "unknown"

    def _extract_tables(
        self,
        inspector,
        schema_name: str,
        include_views: bool = True,
        include_stats: bool = True,
    ) -> list[TableMetadata]:
        """Extract table metadata from a schema."""
        tables = []

        # Get regular tables
        table_names = inspector.get_table_names(schema=schema_name)
        for table_name in table_names:
            table = self._extract_table_metadata(
                inspector, table_name, schema_name, "BASE TABLE", include_stats
            )
            tables.append(table)

        # Get views if requested
        if include_views:
            try:
                view_names = inspector.get_view_names(schema=schema_name)
                for view_name in view_names:
                    view = self._extract_table_metadata(
                        inspector, view_name, schema_name, "VIEW", include_stats=False
                    )
                    tables.append(view)
            except Exception as e:
                logger.warning(f"Could not extract views: {e}")

        return tables

    def _extract_table_metadata(
        self,
        inspector,
        table_name: str,
        schema_name: str,
        table_type: str,
        include_stats: bool,
    ) -> TableMetadata:
        """Extract metadata for a single table."""
        # Get columns
        columns = self._extract_columns(inspector, table_name, schema_name)

        # Get primary keys
        try:
            pk_constraint = inspector.get_pk_constraint(table_name, schema=schema_name)
            primary_keys = pk_constraint.get("constrained_columns", []) if pk_constraint else []
        except Exception:
            primary_keys = []

        # Mark primary key columns
        for col in columns:
            if col.name in primary_keys:
                col.is_primary_key = True

        # Get additional metadata
        comment = self._get_table_comment(table_name, schema_name)
        row_count = None
        size_bytes = None

        if include_stats:
            row_count = self._get_row_count(table_name, schema_name)
            size_bytes = self._get_table_size(table_name, schema_name)

        return TableMetadata(
            name=table_name,
            schema_name=schema_name,
            table_type=table_type,
            columns=columns,
            primary_keys=primary_keys,
            row_count=row_count,
            size_bytes=size_bytes,
            comment=comment,
        )

    def _extract_columns(
        self, inspector, table_name: str, schema_name: str
    ) -> list[ColumnMetadata]:
        """Extract column metadata for a table."""
        columns = []

        try:
            column_info = inspector.get_columns(table_name, schema=schema_name)
        except Exception as e:
            logger.warning(f"Could not get columns for {schema_name}.{table_name}: {e}")
            return columns

        # Get foreign key columns
        fk_columns = set()
        try:
            fk_constraints = inspector.get_foreign_keys(table_name, schema=schema_name)
            for fk in fk_constraints:
                fk_columns.update(fk.get("constrained_columns", []))
        except Exception:
            pass

        for col_info in column_info:
            col_name = col_info["name"]
            data_type = str(col_info.get("type", "UNKNOWN"))

            column = ColumnMetadata(
                name=col_name,
                data_type=data_type,
                table_name=table_name,
                schema_name=schema_name,
                is_nullable=col_info.get("nullable", True),
                is_foreign_key=col_name in fk_columns,
                default_value=str(col_info.get("default")) if col_info.get("default") else None,
            )

            # Extract type-specific attributes
            type_obj = col_info.get("type")
            if hasattr(type_obj, "length") and type_obj.length:
                column.max_length = type_obj.length
            if hasattr(type_obj, "precision") and type_obj.precision:
                column.numeric_precision = type_obj.precision
            if hasattr(type_obj, "scale") and type_obj.scale:
                column.numeric_scale = type_obj.scale

            # Get column comment
            column.comment = self._get_column_comment(col_name, table_name, schema_name)

            columns.append(column)

        return columns

    def _extract_relationships(
        self, inspector, schema_name: str
    ) -> list[RelationshipMetadata]:
        """Extract foreign key relationships from a schema."""
        relationships = []

        table_names = inspector.get_table_names(schema=schema_name)
        for table_name in table_names:
            try:
                fk_constraints = inspector.get_foreign_keys(table_name, schema=schema_name)
                for fk in fk_constraints:
                    for src_col, ref_col in zip(
                        fk.get("constrained_columns", []),
                        fk.get("referred_columns", []),
                    ):
                        relationship = RelationshipMetadata(
                            name=fk.get("name", f"{table_name}_{src_col}_fk"),
                            source_table=table_name,
                            source_column=src_col,
                            target_table=fk.get("referred_table", ""),
                            target_column=ref_col,
                            source_schema=schema_name,
                            target_schema=fk.get("referred_schema") or schema_name,
                        )
                        relationships.append(relationship)
            except Exception as e:
                logger.warning(f"Could not get foreign keys for {table_name}: {e}")

        return relationships

    def _get_table_comment(self, table_name: str, schema_name: str) -> Optional[str]:
        """Get table comment using database-specific query."""
        if self.db_type not in self.QUERIES:
            return None

        query = self.QUERIES[self.db_type].get("table_comment")
        if not query:
            return None

        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text(query),
                    {"table_name": table_name, "schema_name": schema_name},
                )
                row = result.fetchone()
                return row[0] if row else None
        except Exception as e:
            logger.debug(f"Could not get table comment: {e}")
            return None

    def _get_column_comment(
        self, column_name: str, table_name: str, schema_name: str
    ) -> Optional[str]:
        """Get column comment using database-specific query."""
        if self.db_type not in self.QUERIES:
            return None

        query = self.QUERIES[self.db_type].get("column_comment")
        if not query:
            return None

        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text(query),
                    {
                        "column_name": column_name,
                        "table_name": table_name,
                        "schema_name": schema_name,
                    },
                )
                row = result.fetchone()
                return row[0] if row else None
        except Exception as e:
            logger.debug(f"Could not get column comment: {e}")
            return None

    def _get_row_count(self, table_name: str, schema_name: str) -> Optional[int]:
        """Get approximate row count for a table."""
        if self.db_type not in self.QUERIES:
            return None

        query = self.QUERIES[self.db_type].get("row_count")
        if not query:
            return None

        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text(query),
                    {"table_name": table_name, "schema_name": schema_name},
                )
                row = result.fetchone()
                return int(row[0]) if row and row[0] else None
        except Exception as e:
            logger.debug(f"Could not get row count: {e}")
            return None

    def _get_table_size(self, table_name: str, schema_name: str) -> Optional[int]:
        """Get table size in bytes."""
        if self.db_type not in self.QUERIES:
            return None

        query = self.QUERIES[self.db_type].get("table_size")
        if not query:
            return None

        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text(query),
                    {"table_name": table_name, "schema_name": schema_name},
                )
                row = result.fetchone()
                return int(row[0]) if row and row[0] else None
        except Exception as e:
            logger.debug(f"Could not get table size: {e}")
            return None

    def close(self):
        """Close database connection."""
        self.engine.dispose()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


# Convenience functions for quick schema extraction
def extract_postgresql_schema(
    host: str,
    port: int,
    database: str,
    user: str,
    password: str,
    schemas: Optional[list[str]] = None,
) -> DatabaseSchema:
    """Extract schema from PostgreSQL database."""
    conn_string = f"postgresql://{user}:{password}@{host}:{port}/{database}"
    with SchemaExtractor(conn_string) as extractor:
        return extractor.extract_schema(schemas=schemas)


def extract_mysql_schema(
    host: str,
    port: int,
    database: str,
    user: str,
    password: str,
    schemas: Optional[list[str]] = None,
) -> DatabaseSchema:
    """Extract schema from MySQL database."""
    conn_string = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
    with SchemaExtractor(conn_string) as extractor:
        return extractor.extract_schema(schemas=schemas)


def extract_sqlite_schema(database_path: str) -> DatabaseSchema:
    """Extract schema from SQLite database."""
    conn_string = f"sqlite:///{database_path}"
    with SchemaExtractor(conn_string) as extractor:
        return extractor.extract_schema()
