"""
Data lineage graph model and operations.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
import json


class NodeType(str, Enum):
    """Types of nodes in the lineage graph."""
    TABLE = "table"
    COLUMN = "column"
    FILE = "file"
    API = "api"
    REPORT = "report"
    TRANSFORMATION = "transformation"
    EXTERNAL = "external"


class EdgeType(str, Enum):
    """Types of edges in the lineage graph."""
    DIRECT = "direct"  # Direct data flow
    TRANSFORM = "transform"  # Data transformation
    FILTER = "filter"  # Data filtering
    AGGREGATE = "aggregate"  # Data aggregation
    JOIN = "join"  # Data join
    DERIVED = "derived"  # Derived/calculated field


@dataclass
class LineageNode:
    """A node in the lineage graph representing a data asset."""

    id: str
    name: str
    node_type: NodeType
    schema_name: Optional[str] = None
    database: Optional[str] = None
    file_path: Optional[str] = None
    description: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "node_type": self.node_type.value,
            "schema_name": self.schema_name,
            "database": self.database,
            "file_path": self.file_path,
            "description": self.description,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LineageNode":
        """Create from dictionary."""
        data["node_type"] = NodeType(data["node_type"])
        return cls(**data)

    @property
    def qualified_name(self) -> str:
        """Get fully qualified name."""
        parts = []
        if self.database:
            parts.append(self.database)
        if self.schema_name:
            parts.append(self.schema_name)
        parts.append(self.name)
        return ".".join(parts)


@dataclass
class LineageEdge:
    """An edge in the lineage graph representing data flow."""

    source_id: str
    target_id: str
    edge_type: EdgeType = EdgeType.DIRECT
    transformation: Optional[str] = None
    code_reference: Optional[str] = None
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type.value,
            "transformation": self.transformation,
            "code_reference": self.code_reference,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LineageEdge":
        """Create from dictionary."""
        data["edge_type"] = EdgeType(data["edge_type"])
        return cls(**data)


@dataclass
class LineageGraph:
    """Complete data lineage graph."""

    name: str
    nodes: dict[str, LineageNode] = field(default_factory=dict)
    edges: list[LineageEdge] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_node(self, node: LineageNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.id] = node

    def add_edge(self, edge: LineageEdge) -> None:
        """Add an edge to the graph."""
        # Validate that nodes exist
        if edge.source_id not in self.nodes:
            raise ValueError(f"Source node not found: {edge.source_id}")
        if edge.target_id not in self.nodes:
            raise ValueError(f"Target node not found: {edge.target_id}")

        self.edges.append(edge)

    def get_node(self, node_id: str) -> Optional[LineageNode]:
        """Get node by ID."""
        return self.nodes.get(node_id)

    def get_upstream(self, node_id: str) -> list[LineageNode]:
        """Get all upstream nodes (sources) for a node."""
        upstream_ids = set()
        visited = set()

        def traverse(current_id: str):
            if current_id in visited:
                return
            visited.add(current_id)

            for edge in self.edges:
                if edge.target_id == current_id:
                    upstream_ids.add(edge.source_id)
                    traverse(edge.source_id)

        traverse(node_id)
        return [self.nodes[nid] for nid in upstream_ids if nid in self.nodes]

    def get_downstream(self, node_id: str) -> list[LineageNode]:
        """Get all downstream nodes (targets) for a node."""
        downstream_ids = set()
        visited = set()

        def traverse(current_id: str):
            if current_id in visited:
                return
            visited.add(current_id)

            for edge in self.edges:
                if edge.source_id == current_id:
                    downstream_ids.add(edge.target_id)
                    traverse(edge.target_id)

        traverse(node_id)
        return [self.nodes[nid] for nid in downstream_ids if nid in self.nodes]

    def get_direct_upstream(self, node_id: str) -> list[LineageNode]:
        """Get immediate upstream nodes."""
        return [
            self.nodes[edge.source_id]
            for edge in self.edges
            if edge.target_id == node_id and edge.source_id in self.nodes
        ]

    def get_direct_downstream(self, node_id: str) -> list[LineageNode]:
        """Get immediate downstream nodes."""
        return [
            self.nodes[edge.target_id]
            for edge in self.edges
            if edge.source_id == node_id and edge.target_id in self.nodes
        ]

    def get_edges_for_node(self, node_id: str) -> list[LineageEdge]:
        """Get all edges connected to a node."""
        return [
            edge for edge in self.edges
            if edge.source_id == node_id or edge.target_id == node_id
        ]

    def get_path(self, source_id: str, target_id: str) -> list[LineageEdge]:
        """Find path between two nodes using BFS."""
        if source_id not in self.nodes or target_id not in self.nodes:
            return []

        from collections import deque

        queue = deque([(source_id, [])])
        visited = {source_id}

        while queue:
            current_id, path = queue.popleft()

            if current_id == target_id:
                return path

            for edge in self.edges:
                if edge.source_id == current_id and edge.target_id not in visited:
                    visited.add(edge.target_id)
                    queue.append((edge.target_id, path + [edge]))

        return []

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
            "edges": [edge.to_dict() for edge in self.edges],
            "created_at": self.created_at.isoformat(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LineageGraph":
        """Create from dictionary."""
        nodes = {
            nid: LineageNode.from_dict(node_data)
            for nid, node_data in data.get("nodes", {}).items()
        }
        edges = [LineageEdge.from_dict(e) for e in data.get("edges", [])]

        return cls(
            name=data["name"],
            nodes=nodes,
            edges=edges,
            created_at=datetime.fromisoformat(data.get("created_at", datetime.now().isoformat())),
            metadata=data.get("metadata", {}),
        )

    def to_json(self, indent: int = 2) -> str:
        """Export to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "LineageGraph":
        """Import from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def to_networkx(self):
        """Convert to NetworkX graph for analysis."""
        try:
            import networkx as nx
        except ImportError:
            raise ImportError("networkx is required. Install with: pip install networkx")

        G = nx.DiGraph()

        # Add nodes with attributes
        for node_id, node in self.nodes.items():
            G.add_node(
                node_id,
                name=node.name,
                node_type=node.node_type.value,
                **node.metadata,
            )

        # Add edges with attributes
        for edge in self.edges:
            G.add_edge(
                edge.source_id,
                edge.target_id,
                edge_type=edge.edge_type.value,
                transformation=edge.transformation,
                confidence=edge.confidence,
            )

        return G

    def get_stats(self) -> dict[str, Any]:
        """Get graph statistics."""
        node_types = {}
        for node in self.nodes.values():
            node_types[node.node_type.value] = node_types.get(node.node_type.value, 0) + 1

        edge_types = {}
        for edge in self.edges:
            edge_types[edge.edge_type.value] = edge_types.get(edge.edge_type.value, 0) + 1

        return {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "node_types": node_types,
            "edge_types": edge_types,
        }
