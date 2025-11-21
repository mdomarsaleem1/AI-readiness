"""
AI Labeling Engine using Gemini LLM.

Provides AI-powered labeling of tables and columns using
code context from the embedding store.
"""

import json
import logging
from typing import Any, Optional

from tenacity import retry, stop_after_attempt, wait_exponential

from ..db.models import ColumnMetadata, DatabaseSchema, TableMetadata
from ..embeddings.embedding_store import EmbeddingStore, SearchResult
from .prompts import PromptTemplates

logger = logging.getLogger(__name__)


class LabelingEngine:
    """AI-powered labeling engine using Gemini LLM."""

    def __init__(
        self,
        api_key: str,
        embedding_store: Optional[EmbeddingStore] = None,
        model_name: str = "gemini-pro",
        temperature: float = 0.3,
        max_output_tokens: int = 2048,
    ):
        """
        Initialize labeling engine.

        Args:
            api_key: Gemini API key
            embedding_store: Optional embedding store for code context
            model_name: Gemini model name
            temperature: Generation temperature
            max_output_tokens: Maximum output tokens
        """
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError(
                "google-generativeai is required. Install with: pip install google-generativeai"
            )

        self.api_key = api_key
        self.embedding_store = embedding_store
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

        # Configure API
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        self.genai = genai

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def _generate(self, prompt: str) -> str:
        """Generate text using Gemini."""
        generation_config = self.genai.GenerationConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )

        response = self.model.generate_content(
            prompt,
            generation_config=generation_config,
        )

        return response.text

    def _get_code_context(
        self,
        query: str,
        k: int = 5,
    ) -> str:
        """Get relevant code context from embedding store."""
        if not self.embedding_store:
            return "No code context available."

        results = self.embedding_store.search(query, k=k)

        if not results:
            return "No relevant code found."

        context_parts = []
        for result in results:
            context_parts.append(
                f"### {result.metadata.source} ({result.metadata.content_type})\n"
                f"```\n{result.metadata.content[:2000]}\n```\n"
            )

        return "\n".join(context_parts)

    def _parse_json_response(self, response: str) -> Any:
        """Parse JSON from LLM response."""
        # Clean up response
        response = response.strip()

        # Remove markdown code blocks if present
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]

        response = response.strip()

        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            logger.debug(f"Response was: {response}")
            return None

    def label_table(
        self,
        table: TableMetadata,
        include_code_context: bool = True,
    ) -> TableMetadata:
        """
        Generate AI labels for a table.

        Args:
            table: Table metadata to label
            include_code_context: Whether to include code context

        Returns:
            Updated table metadata with AI labels
        """
        # Get code context
        code_context = ""
        if include_code_context:
            code_context = self._get_code_context(
                f"database table {table.name} SQL operations queries",
                k=5,
            )

        # Format columns
        columns_str = ", ".join([
            f"{col.name} ({col.data_type})"
            for col in table.columns[:20]  # Limit columns shown
        ])

        # Generate prompt
        prompt = PromptTemplates.TABLE_LABELING.format(
            table_name=table.name,
            schema_name=table.schema_name,
            columns=columns_str,
            primary_keys=", ".join(table.primary_keys),
            row_count=table.row_count or "unknown",
            comment=table.comment or "None",
            code_context=code_context,
        )

        # Generate labels
        try:
            response = self._generate(prompt)
            labels = self._parse_json_response(response)

            if labels:
                table.ai_label = labels.get("ai_label")
                table.ai_description = labels.get("ai_description")
                table.ai_domain = labels.get("ai_domain")
                table.ai_data_classification = labels.get("ai_data_classification")

                logger.info(f"Labeled table: {table.name} -> {table.ai_label}")
            else:
                logger.warning(f"Could not parse labels for table: {table.name}")

        except Exception as e:
            logger.error(f"Failed to label table {table.name}: {e}")

        return table

    def label_column(
        self,
        column: ColumnMetadata,
        table: Optional[TableMetadata] = None,
        include_code_context: bool = True,
    ) -> ColumnMetadata:
        """
        Generate AI labels for a column.

        Args:
            column: Column metadata to label
            table: Parent table metadata for context
            include_code_context: Whether to include code context

        Returns:
            Updated column metadata with AI labels
        """
        # Get code context
        code_context = ""
        if include_code_context:
            code_context = self._get_code_context(
                f"table {column.table_name} column {column.name} field",
                k=3,
            )

        # Format other columns for context
        other_columns = ""
        if table:
            other_columns = ", ".join([
                col.name for col in table.columns if col.name != column.name
            ][:15])

        # Generate prompt
        prompt = PromptTemplates.COLUMN_LABELING.format(
            column_name=column.name,
            table_name=column.table_name,
            data_type=column.data_type,
            is_nullable=column.is_nullable,
            is_primary_key=column.is_primary_key,
            is_foreign_key=column.is_foreign_key,
            default_value=column.default_value or "None",
            comment=column.comment or "None",
            table_description=table.ai_description if table else "Unknown",
            other_columns=other_columns or "None",
            code_context=code_context,
        )

        # Generate labels
        try:
            response = self._generate(prompt)
            labels = self._parse_json_response(response)

            if labels:
                column.ai_label = labels.get("ai_label")
                column.ai_description = labels.get("ai_description")
                column.ai_semantic_type = labels.get("ai_semantic_type")
                column.ai_pii_classification = labels.get("ai_pii_classification")

                logger.debug(f"Labeled column: {column.table_name}.{column.name}")
            else:
                logger.warning(f"Could not parse labels for column: {column.name}")

        except Exception as e:
            logger.error(f"Failed to label column {column.name}: {e}")

        return column

    def label_schema(
        self,
        schema: DatabaseSchema,
        include_code_context: bool = True,
        batch_size: int = 5,
    ) -> DatabaseSchema:
        """
        Generate AI labels for entire schema.

        Args:
            schema: Database schema to label
            include_code_context: Whether to include code context
            batch_size: Number of items to process at once

        Returns:
            Updated schema with AI labels
        """
        logger.info(f"Labeling schema: {schema.database_name}")

        # Label tables first
        for i, table in enumerate(schema.tables):
            logger.info(f"Labeling table {i + 1}/{len(schema.tables)}: {table.name}")
            self.label_table(table, include_code_context=include_code_context)

            # Label columns for this table
            for j, column in enumerate(table.columns):
                self.label_column(
                    column,
                    table=table,
                    include_code_context=include_code_context,
                )

        logger.info(f"Completed labeling schema: {schema.database_name}")
        return schema

    def label_tables_batch(
        self,
        tables: list[TableMetadata],
        include_code_context: bool = True,
    ) -> list[TableMetadata]:
        """
        Label multiple tables in batch.

        Args:
            tables: List of tables to label
            include_code_context: Whether to include code context

        Returns:
            Updated tables with AI labels
        """
        # Format tables info
        tables_info = "\n".join([
            f"- {t.schema_name}.{t.name}: columns=[{', '.join([c.name for c in t.columns[:10]])}]"
            for t in tables
        ])

        # Get code context
        code_context = ""
        if include_code_context:
            table_names = " ".join([t.name for t in tables])
            code_context = self._get_code_context(
                f"database tables {table_names} SQL operations",
                k=10,
            )

        prompt = PromptTemplates.BATCH_TABLE_LABELING.format(
            tables_info=tables_info,
            code_context=code_context,
        )

        try:
            response = self._generate(prompt)
            labels_list = self._parse_json_response(response)

            if labels_list:
                # Map labels back to tables
                labels_map = {l["table_name"]: l for l in labels_list}

                for table in tables:
                    if table.name in labels_map:
                        labels = labels_map[table.name]
                        table.ai_label = labels.get("ai_label")
                        table.ai_description = labels.get("ai_description")
                        table.ai_domain = labels.get("ai_domain")
                        table.ai_data_classification = labels.get("ai_data_classification")

                logger.info(f"Batch labeled {len(tables)} tables")

        except Exception as e:
            logger.error(f"Failed to batch label tables: {e}")

        return tables

    def analyze_data_lineage(
        self,
        table_name: str,
        column_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Analyze data lineage for a table or column.

        Args:
            table_name: Table name to analyze
            column_name: Optional column name for specific lineage

        Returns:
            Data lineage information
        """
        # Get code context
        query = f"table {table_name}"
        if column_name:
            query += f" column {column_name}"
        query += " SQL query transform"

        code_context = self._get_code_context(query, k=10)

        # Get SQL queries from context
        sql_queries = "No SQL queries found."
        if self.embedding_store:
            sql_results = self.embedding_store.search(
                f"{table_name} SELECT INSERT UPDATE",
                k=5,
                content_type="sql",
            )
            if sql_results:
                sql_queries = "\n".join([
                    f"```sql\n{r.metadata.content[:1000]}\n```"
                    for r in sql_results
                ])

        prompt = PromptTemplates.DATA_LINEAGE.format(
            source_table=table_name,
            source_column=column_name or "N/A",
            code_context=code_context,
            sql_queries=sql_queries,
        )

        try:
            response = self._generate(prompt)
            lineage = self._parse_json_response(response)
            return lineage or {}

        except Exception as e:
            logger.error(f"Failed to analyze lineage for {table_name}: {e}")
            return {}


class MockLabelingEngine:
    """Mock labeling engine for testing without API calls."""

    def __init__(self, *args, **kwargs):
        """Initialize mock engine."""
        pass

    def label_table(self, table: TableMetadata, **kwargs) -> TableMetadata:
        """Generate mock labels for table."""
        table.ai_label = f"{table.name.replace('_', ' ').title()} Table"
        table.ai_description = f"Stores {table.name.replace('_', ' ')} data"
        table.ai_domain = "general"
        table.ai_data_classification = "internal"
        return table

    def label_column(
        self, column: ColumnMetadata, table: Optional[TableMetadata] = None, **kwargs
    ) -> ColumnMetadata:
        """Generate mock labels for column."""
        column.ai_label = column.name.replace("_", " ").title()
        column.ai_description = f"The {column.name.replace('_', ' ')} value"
        column.ai_semantic_type = "other"
        column.ai_pii_classification = "none"
        return column

    def label_schema(self, schema: DatabaseSchema, **kwargs) -> DatabaseSchema:
        """Label entire schema with mock data."""
        for table in schema.tables:
            self.label_table(table)
            for column in table.columns:
                self.label_column(column, table=table)
        return schema

    def analyze_data_lineage(self, table_name: str, **kwargs) -> dict[str, Any]:
        """Return mock lineage data."""
        return {
            "sources": [{"type": "table", "name": "source_table", "confidence": 0.8}],
            "transformations": [],
            "targets": [{"type": "table", "name": "target_table", "confidence": 0.8}],
            "validations": [],
        }
