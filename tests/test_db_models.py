"""
Tests for database models.
"""

import pytest
from datetime import datetime

from ai_readiness.db.models import (
    ColumnMetadata,
    TableMetadata,
    RelationshipMetadata,
    DatabaseSchema,
)


class TestColumnMetadata:
    """Tests for ColumnMetadata model."""

    def test_create_column(self):
        """Test creating a column metadata object."""
        column = ColumnMetadata(
            name="user_id",
            data_type="INTEGER",
            table_name="users",
            schema_name="public",
            is_primary_key=True,
        )

        assert column.name == "user_id"
        assert column.data_type == "INTEGER"
        assert column.is_primary_key is True
        assert column.is_nullable is True  # default

    def test_column_to_dict(self):
        """Test converting column to dictionary."""
        column = ColumnMetadata(
            name="email",
            data_type="VARCHAR(255)",
            table_name="users",
            ai_label="Email Address",
            ai_semantic_type="email",
            ai_pii_classification="medium",
        )

        data = column.to_dict()

        assert data["name"] == "email"
        assert data["ai_label"] == "Email Address"
        assert data["ai_semantic_type"] == "email"
        assert data["ai_pii_classification"] == "medium"

    def test_column_from_dict(self):
        """Test creating column from dictionary."""
        data = {
            "name": "phone",
            "data_type": "VARCHAR(20)",
            "table_name": "contacts",
            "schema_name": "public",
            "is_nullable": False,
            "ai_semantic_type": "phone",
        }

        column = ColumnMetadata.from_dict(data)

        assert column.name == "phone"
        assert column.is_nullable is False
        assert column.ai_semantic_type == "phone"


class TestTableMetadata:
    """Tests for TableMetadata model."""

    def test_create_table(self):
        """Test creating a table metadata object."""
        columns = [
            ColumnMetadata(name="id", data_type="INTEGER", table_name="users"),
            ColumnMetadata(name="name", data_type="VARCHAR(100)", table_name="users"),
        ]

        table = TableMetadata(
            name="users",
            schema_name="public",
            columns=columns,
            primary_keys=["id"],
            row_count=1000,
        )

        assert table.name == "users"
        assert len(table.columns) == 2
        assert table.row_count == 1000

    def test_table_to_dict(self):
        """Test converting table to dictionary."""
        table = TableMetadata(
            name="orders",
            schema_name="public",
            ai_label="Customer Orders",
            ai_domain="order",
        )

        data = table.to_dict()

        assert data["name"] == "orders"
        assert data["ai_label"] == "Customer Orders"
        assert data["ai_domain"] == "order"

    def test_table_from_dict(self):
        """Test creating table from dictionary."""
        data = {
            "name": "products",
            "schema_name": "public",
            "table_type": "BASE TABLE",
            "columns": [
                {
                    "name": "product_id",
                    "data_type": "INTEGER",
                    "table_name": "products",
                    "schema_name": "public",
                }
            ],
            "primary_keys": ["product_id"],
            "row_count": 500,
        }

        table = TableMetadata.from_dict(data)

        assert table.name == "products"
        assert len(table.columns) == 1
        assert table.columns[0].name == "product_id"


class TestDatabaseSchema:
    """Tests for DatabaseSchema model."""

    def test_create_schema(self):
        """Test creating a database schema object."""
        schema = DatabaseSchema(
            database_name="test_db",
            database_type="postgresql",
        )

        assert schema.database_name == "test_db"
        assert schema.database_type == "postgresql"
        assert len(schema.tables) == 0

    def test_schema_get_table(self):
        """Test getting a table from schema."""
        table = TableMetadata(name="users", schema_name="public")
        schema = DatabaseSchema(
            database_name="test_db",
            database_type="postgresql",
            tables=[table],
        )

        result = schema.get_table("users", "public")
        assert result is not None
        assert result.name == "users"

        result = schema.get_table("nonexistent")
        assert result is None

    def test_schema_get_all_columns(self):
        """Test getting all columns from schema."""
        columns = [
            ColumnMetadata(name="id", data_type="INTEGER", table_name="users"),
            ColumnMetadata(name="name", data_type="VARCHAR", table_name="users"),
        ]
        table = TableMetadata(name="users", columns=columns)
        schema = DatabaseSchema(
            database_name="test_db",
            database_type="postgresql",
            tables=[table],
        )

        all_columns = schema.get_all_columns()
        assert len(all_columns) == 2

    def test_schema_to_dict_and_back(self):
        """Test round-trip serialization."""
        columns = [
            ColumnMetadata(
                name="id",
                data_type="INTEGER",
                table_name="users",
                schema_name="public",
            ),
        ]
        table = TableMetadata(name="users", columns=columns)
        relationship = RelationshipMetadata(
            name="fk_orders_users",
            source_table="orders",
            source_column="user_id",
            target_table="users",
            target_column="id",
        )

        schema = DatabaseSchema(
            database_name="test_db",
            database_type="postgresql",
            tables=[table],
            relationships=[relationship],
        )

        # Convert to dict and back
        data = schema.to_dict()
        restored = DatabaseSchema.from_dict(data)

        assert restored.database_name == schema.database_name
        assert len(restored.tables) == 1
        assert len(restored.relationships) == 1
        assert restored.tables[0].name == "users"
