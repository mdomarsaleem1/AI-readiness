"""
Data lineage analyzer that combines code analysis with AI insights.
"""

import logging
import re
from typing import Any, Optional

from ..db.models import DatabaseSchema, TableMetadata
from ..embeddings.embedding_store import EmbeddingStore
from ..scrapers.models import ScrapedCodebase
from .lineage_graph import (
    EdgeType,
    LineageEdge,
    LineageGraph,
    LineageNode,
    NodeType,
)

logger = logging.getLogger(__name__)


class LineageAnalyzer:
    """Analyze code and schema to build data lineage graphs."""

    # SQL patterns for extracting lineage
    SQL_PATTERNS = {
        "select_from": re.compile(
            r"SELECT\s+.*?\s+FROM\s+([`\"\[]?\w+[`\"\]]?(?:\s*,\s*[`\"\[]?\w+[`\"\]]?)*)",
            re.IGNORECASE | re.DOTALL,
        ),
        "join": re.compile(
            r"JOIN\s+([`\"\[]?\w+[`\"\]]?)\s+(?:AS\s+\w+\s+)?ON",
            re.IGNORECASE,
        ),
        "insert_into": re.compile(
            r"INSERT\s+INTO\s+([`\"\[]?\w+[`\"\]]?)",
            re.IGNORECASE,
        ),
        "update": re.compile(
            r"UPDATE\s+([`\"\[]?\w+[`\"\]]?)\s+SET",
            re.IGNORECASE,
        ),
        "create_table_as": re.compile(
            r"CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?TABLE\s+([`\"\[]?\w+[`\"\]]?)\s+AS\s+SELECT",
            re.IGNORECASE,
        ),
        "create_view": re.compile(
            r"CREATE\s+(?:OR\s+REPLACE\s+)?VIEW\s+([`\"\[]?\w+[`\"\]]?)\s+AS\s+SELECT",
            re.IGNORECASE,
        ),
        "merge_into": re.compile(
            r"MERGE\s+INTO\s+([`\"\[]?\w+[`\"\]]?)",
            re.IGNORECASE,
        ),
    }

    def __init__(
        self,
        schema: Optional[DatabaseSchema] = None,
        codebase: Optional[ScrapedCodebase] = None,
        embedding_store: Optional[EmbeddingStore] = None,
    ):
        """
        Initialize lineage analyzer.

        Args:
            schema: Database schema for context
            codebase: Scraped codebase for code analysis
            embedding_store: Embedding store for semantic search
        """
        self.schema = schema
        self.codebase = codebase
        self.embedding_store = embedding_store

        # Build table name lookup
        self.known_tables: set[str] = set()
        if schema:
            for table in schema.tables:
                self.known_tables.add(table.name.lower())
                self.known_tables.add(f"{table.schema_name}.{table.name}".lower())

    def analyze(self) -> LineageGraph:
        """
        Analyze code and schema to build lineage graph.

        Returns:
            Complete lineage graph
        """
        graph = LineageGraph(
            name=self.schema.database_name if self.schema else "codebase",
        )

        # Add schema nodes
        if self.schema:
            self._add_schema_nodes(graph)

        # Analyze code for lineage
        if self.codebase:
            self._analyze_codebase(graph)

        logger.info(
            f"Built lineage graph with {len(graph.nodes)} nodes and {len(graph.edges)} edges"
        )

        return graph

    def _add_schema_nodes(self, graph: LineageGraph) -> None:
        """Add database schema nodes to the graph."""
        if not self.schema:
            return

        for table in self.schema.tables:
            # Add table node
            table_id = self._make_table_id(table.name, table.schema_name)
            node = LineageNode(
                id=table_id,
                name=table.name,
                node_type=NodeType.TABLE,
                schema_name=table.schema_name,
                database=self.schema.database_name,
                description=table.ai_description or table.comment,
                metadata={
                    "row_count": table.row_count,
                    "columns": [c.name for c in table.columns],
                    "ai_domain": table.ai_domain,
                },
            )
            graph.add_node(node)

            # Add column nodes for important columns
            for column in table.columns:
                if column.is_primary_key or column.is_foreign_key:
                    column_id = f"{table_id}.{column.name}"
                    col_node = LineageNode(
                        id=column_id,
                        name=column.name,
                        node_type=NodeType.COLUMN,
                        schema_name=table.schema_name,
                        database=self.schema.database_name,
                        description=column.ai_description or column.comment,
                        metadata={
                            "table": table.name,
                            "data_type": column.data_type,
                            "is_pk": column.is_primary_key,
                            "is_fk": column.is_foreign_key,
                        },
                    )
                    graph.add_node(col_node)

        # Add relationship edges from foreign keys
        for rel in self.schema.relationships:
            source_id = self._make_table_id(rel.source_table, rel.source_schema)
            target_id = self._make_table_id(rel.target_table, rel.target_schema)

            if source_id in graph.nodes and target_id in graph.nodes:
                edge = LineageEdge(
                    source_id=target_id,  # FK points from referenced to referencing
                    target_id=source_id,
                    edge_type=EdgeType.DIRECT,
                    transformation=f"FK: {rel.source_column} -> {rel.target_column}",
                    confidence=1.0,
                    metadata={"relationship_name": rel.name},
                )
                graph.add_edge(edge)

    def _analyze_codebase(self, graph: LineageGraph) -> None:
        """Analyze codebase for data lineage patterns."""
        if not self.codebase:
            return

        for code_file in self.codebase.files:
            # Add file node
            file_id = f"file:{code_file.relative_path}"
            file_node = LineageNode(
                id=file_id,
                name=code_file.relative_path,
                node_type=NodeType.FILE,
                file_path=code_file.path,
                metadata={
                    "language": code_file.language,
                    "functions": code_file.functions,
                },
            )
            graph.add_node(file_node)

            # Analyze SQL in the file
            self._analyze_sql_lineage(graph, code_file, file_id)

            # Analyze table references
            for table_ref in code_file.table_references:
                table_id = self._find_table_id(graph, table_ref)
                if table_id:
                    # File references the table
                    edge = LineageEdge(
                        source_id=table_id,
                        target_id=file_id,
                        edge_type=EdgeType.DIRECT,
                        code_reference=code_file.relative_path,
                        confidence=0.8,
                    )
                    graph.add_edge(edge)

    def _analyze_sql_lineage(
        self,
        graph: LineageGraph,
        code_file,
        file_id: str,
    ) -> None:
        """Analyze SQL statements for lineage patterns."""
        for sql_query in code_file.sql_queries:
            lineage_info = self._extract_sql_lineage(sql_query)

            # Create transformation node for complex queries
            if lineage_info["sources"] and lineage_info["targets"]:
                transform_id = f"transform:{file_id}:{hash(sql_query) % 10000}"
                transform_node = LineageNode(
                    id=transform_id,
                    name=f"Transform in {code_file.relative_path}",
                    node_type=NodeType.TRANSFORMATION,
                    file_path=code_file.path,
                    description=sql_query[:200],
                )
                graph.add_node(transform_node)

                # Connect sources to transformation
                for source_table in lineage_info["sources"]:
                    source_id = self._find_table_id(graph, source_table)
                    if source_id:
                        edge = LineageEdge(
                            source_id=source_id,
                            target_id=transform_id,
                            edge_type=EdgeType.DIRECT,
                            code_reference=code_file.relative_path,
                            confidence=0.9,
                        )
                        graph.add_edge(edge)

                # Connect transformation to targets
                for target_table in lineage_info["targets"]:
                    target_id = self._find_table_id(graph, target_table)
                    if target_id:
                        edge = LineageEdge(
                            source_id=transform_id,
                            target_id=target_id,
                            edge_type=EdgeType.TRANSFORM,
                            code_reference=code_file.relative_path,
                            transformation=sql_query[:500],
                            confidence=0.9,
                        )
                        graph.add_edge(edge)

    def _extract_sql_lineage(self, sql: str) -> dict[str, list[str]]:
        """Extract source and target tables from SQL statement."""
        sources = set()
        targets = set()

        # Extract SELECT sources
        for match in self.SQL_PATTERNS["select_from"].finditer(sql):
            tables = match.group(1)
            for table in re.split(r",\s*", tables):
                table = self._clean_table_name(table)
                if table:
                    sources.add(table)

        # Extract JOIN sources
        for match in self.SQL_PATTERNS["join"].finditer(sql):
            table = self._clean_table_name(match.group(1))
            if table:
                sources.add(table)

        # Extract INSERT targets
        for match in self.SQL_PATTERNS["insert_into"].finditer(sql):
            table = self._clean_table_name(match.group(1))
            if table:
                targets.add(table)

        # Extract UPDATE targets
        for match in self.SQL_PATTERNS["update"].finditer(sql):
            table = self._clean_table_name(match.group(1))
            if table:
                targets.add(table)

        # Extract CREATE TABLE AS targets
        for match in self.SQL_PATTERNS["create_table_as"].finditer(sql):
            table = self._clean_table_name(match.group(1))
            if table:
                targets.add(table)

        # Extract CREATE VIEW targets
        for match in self.SQL_PATTERNS["create_view"].finditer(sql):
            table = self._clean_table_name(match.group(1))
            if table:
                targets.add(table)

        # Extract MERGE targets
        for match in self.SQL_PATTERNS["merge_into"].finditer(sql):
            table = self._clean_table_name(match.group(1))
            if table:
                targets.add(table)

        return {
            "sources": list(sources - targets),  # Remove targets from sources
            "targets": list(targets),
        }

    def _clean_table_name(self, name: str) -> str:
        """Clean table name by removing quotes and whitespace."""
        if not name:
            return ""
        return name.strip().strip("`\"[]").split()[0]

    def _make_table_id(self, table_name: str, schema_name: str = "public") -> str:
        """Create unique table identifier."""
        return f"table:{schema_name}.{table_name}"

    def _find_table_id(self, graph: LineageGraph, table_name: str) -> Optional[str]:
        """Find table node ID in graph."""
        table_name = table_name.lower()

        # Direct lookup
        for node_id, node in graph.nodes.items():
            if node.node_type == NodeType.TABLE:
                if node.name.lower() == table_name:
                    return node_id

        return None

    def get_table_lineage(
        self,
        table_name: str,
        graph: Optional[LineageGraph] = None,
    ) -> dict[str, Any]:
        """
        Get lineage for a specific table.

        Args:
            table_name: Name of the table
            graph: Optional pre-built graph

        Returns:
            Dictionary with upstream/downstream information
        """
        if graph is None:
            graph = self.analyze()

        table_id = self._find_table_id(graph, table_name)
        if not table_id:
            return {"error": f"Table not found: {table_name}"}

        upstream = graph.get_upstream(table_id)
        downstream = graph.get_downstream(table_id)

        return {
            "table": table_name,
            "upstream": [
                {
                    "id": n.id,
                    "name": n.name,
                    "type": n.node_type.value,
                }
                for n in upstream
            ],
            "downstream": [
                {
                    "id": n.id,
                    "name": n.name,
                    "type": n.node_type.value,
                }
                for n in downstream
            ],
            "direct_sources": [
                n.name for n in graph.get_direct_upstream(table_id)
            ],
            "direct_targets": [
                n.name for n in graph.get_direct_downstream(table_id)
            ],
        }

    def find_data_path(
        self,
        source_table: str,
        target_table: str,
        graph: Optional[LineageGraph] = None,
    ) -> list[dict[str, Any]]:
        """
        Find data flow path between two tables.

        Args:
            source_table: Source table name
            target_table: Target table name
            graph: Optional pre-built graph

        Returns:
            List of steps in the data path
        """
        if graph is None:
            graph = self.analyze()

        source_id = self._find_table_id(graph, source_table)
        target_id = self._find_table_id(graph, target_table)

        if not source_id or not target_id:
            return []

        path = graph.get_path(source_id, target_id)

        return [
            {
                "from": edge.source_id,
                "to": edge.target_id,
                "type": edge.edge_type.value,
                "transformation": edge.transformation,
                "code_reference": edge.code_reference,
            }
            for edge in path
        ]
