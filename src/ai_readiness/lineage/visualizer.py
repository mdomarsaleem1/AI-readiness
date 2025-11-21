"""
Data lineage visualization using Graphviz and matplotlib.
"""

import logging
from pathlib import Path
from typing import Any, Optional

from .lineage_graph import LineageGraph, NodeType, EdgeType

logger = logging.getLogger(__name__)


class LineageVisualizer:
    """Generate visualizations for data lineage graphs."""

    # Node colors by type
    NODE_COLORS = {
        NodeType.TABLE: "#4CAF50",  # Green
        NodeType.COLUMN: "#8BC34A",  # Light green
        NodeType.FILE: "#2196F3",  # Blue
        NodeType.API: "#9C27B0",  # Purple
        NodeType.REPORT: "#FF9800",  # Orange
        NodeType.TRANSFORMATION: "#FFC107",  # Amber
        NodeType.EXTERNAL: "#607D8B",  # Blue-grey
    }

    # Edge colors by type
    EDGE_COLORS = {
        EdgeType.DIRECT: "#333333",
        EdgeType.TRANSFORM: "#E91E63",
        EdgeType.FILTER: "#00BCD4",
        EdgeType.AGGREGATE: "#9C27B0",
        EdgeType.JOIN: "#FF5722",
        EdgeType.DERIVED: "#795548",
    }

    def __init__(self, graph: LineageGraph):
        """
        Initialize visualizer with a lineage graph.

        Args:
            graph: LineageGraph to visualize
        """
        self.graph = graph

    def to_graphviz(self) -> str:
        """
        Generate Graphviz DOT format string.

        Returns:
            DOT format graph string
        """
        lines = [
            "digraph lineage {",
            "    rankdir=LR;",
            "    node [shape=box, style=filled, fontname=Arial];",
            "    edge [fontname=Arial, fontsize=10];",
            "",
        ]

        # Add nodes
        for node_id, node in self.graph.nodes.items():
            color = self.NODE_COLORS.get(node.node_type, "#CCCCCC")
            label = self._escape_label(node.name)

            # Truncate long labels
            if len(label) > 30:
                label = label[:27] + "..."

            node_attrs = [
                f'label="{label}"',
                f'fillcolor="{color}"',
                f'tooltip="{self._escape_label(node.description or node.name)}"',
            ]

            # Shape based on type
            if node.node_type == NodeType.TRANSFORMATION:
                node_attrs.append('shape=ellipse')
            elif node.node_type == NodeType.FILE:
                node_attrs.append('shape=note')
            elif node.node_type == NodeType.COLUMN:
                node_attrs.append('shape=oval')

            safe_id = self._safe_node_id(node_id)
            lines.append(f'    {safe_id} [{", ".join(node_attrs)}];')

        lines.append("")

        # Add edges
        for edge in self.graph.edges:
            color = self.EDGE_COLORS.get(edge.edge_type, "#333333")
            source = self._safe_node_id(edge.source_id)
            target = self._safe_node_id(edge.target_id)

            edge_attrs = [f'color="{color}"']

            if edge.transformation:
                label = self._escape_label(edge.transformation[:50])
                edge_attrs.append(f'label="{label}"')

            if edge.confidence < 1.0:
                edge_attrs.append(f'style=dashed')

            lines.append(f'    {source} -> {target} [{", ".join(edge_attrs)}];')

        lines.append("}")

        return "\n".join(lines)

    def _safe_node_id(self, node_id: str) -> str:
        """Convert node ID to safe Graphviz identifier."""
        # Replace special characters
        safe = node_id.replace(":", "_").replace(".", "_").replace("/", "_")
        safe = safe.replace("-", "_").replace(" ", "_")
        # Ensure starts with letter
        if safe[0].isdigit():
            safe = "n_" + safe
        return f'"{safe}"'

    def _escape_label(self, text: str) -> str:
        """Escape special characters for Graphviz labels."""
        if not text:
            return ""
        return text.replace('"', '\\"').replace("\n", "\\n")

    def render(
        self,
        output_path: str | Path,
        format: str = "png",
        engine: str = "dot",
    ) -> Path:
        """
        Render graph to image file.

        Args:
            output_path: Output file path (without extension)
            format: Output format (png, svg, pdf)
            engine: Graphviz engine (dot, neato, fdp, circo)

        Returns:
            Path to rendered file
        """
        try:
            import graphviz
        except ImportError:
            raise ImportError("graphviz is required. Install with: pip install graphviz")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Create Graphviz source
        dot_source = self.to_graphviz()

        # Render
        source = graphviz.Source(dot_source, engine=engine)
        rendered_path = source.render(
            filename=str(output_path),
            format=format,
            cleanup=True,
        )

        logger.info(f"Rendered lineage graph to: {rendered_path}")
        return Path(rendered_path)

    def save_dot(self, output_path: str | Path) -> Path:
        """
        Save graph as DOT file.

        Args:
            output_path: Output file path

        Returns:
            Path to DOT file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        dot_source = self.to_graphviz()
        output_path.write_text(dot_source)

        logger.info(f"Saved DOT file to: {output_path}")
        return output_path

    def to_mermaid(self) -> str:
        """
        Generate Mermaid flowchart format.

        Returns:
            Mermaid format graph string
        """
        lines = ["flowchart LR"]

        # Add nodes with styling
        for node_id, node in self.graph.nodes.items():
            safe_id = self._mermaid_id(node_id)
            label = node.name.replace('"', "'")

            if node.node_type == NodeType.TABLE:
                lines.append(f"    {safe_id}[({label})]")
            elif node.node_type == NodeType.TRANSFORMATION:
                lines.append(f"    {safe_id}{{{label}}}")
            elif node.node_type == NodeType.FILE:
                lines.append(f"    {safe_id}[/{label}/]")
            else:
                lines.append(f"    {safe_id}[{label}]")

        lines.append("")

        # Add edges
        for edge in self.graph.edges:
            source = self._mermaid_id(edge.source_id)
            target = self._mermaid_id(edge.target_id)

            if edge.edge_type == EdgeType.TRANSFORM:
                lines.append(f"    {source} ==> {target}")
            elif edge.edge_type == EdgeType.DIRECT:
                lines.append(f"    {source} --> {target}")
            else:
                lines.append(f"    {source} -.-> {target}")

        return "\n".join(lines)

    def _mermaid_id(self, node_id: str) -> str:
        """Convert node ID to Mermaid-safe identifier."""
        return node_id.replace(":", "_").replace(".", "_").replace("/", "_").replace("-", "_")

    def to_d3_json(self) -> dict[str, Any]:
        """
        Generate D3.js compatible JSON format.

        Returns:
            Dictionary with nodes and links for D3
        """
        nodes = []
        node_index = {}

        for i, (node_id, node) in enumerate(self.graph.nodes.items()):
            node_index[node_id] = i
            nodes.append({
                "id": node_id,
                "name": node.name,
                "group": node.node_type.value,
                "description": node.description,
                **node.metadata,
            })

        links = []
        for edge in self.graph.edges:
            if edge.source_id in node_index and edge.target_id in node_index:
                links.append({
                    "source": node_index[edge.source_id],
                    "target": node_index[edge.target_id],
                    "type": edge.edge_type.value,
                    "value": edge.confidence,
                })

        return {"nodes": nodes, "links": links}

    def plot_matplotlib(
        self,
        output_path: Optional[str | Path] = None,
        figsize: tuple[int, int] = (16, 10),
    ):
        """
        Plot graph using matplotlib and networkx.

        Args:
            output_path: Optional path to save figure
            figsize: Figure size
        """
        try:
            import matplotlib.pyplot as plt
            import networkx as nx
        except ImportError:
            raise ImportError(
                "matplotlib and networkx are required. "
                "Install with: pip install matplotlib networkx"
            )

        # Convert to NetworkX
        G = self.graph.to_networkx()

        # Create figure
        plt.figure(figsize=figsize)

        # Layout
        pos = nx.spring_layout(G, k=2, iterations=50)

        # Node colors
        node_colors = []
        for node_id in G.nodes():
            node = self.graph.nodes.get(node_id)
            if node:
                color = self.NODE_COLORS.get(node.node_type, "#CCCCCC")
            else:
                color = "#CCCCCC"
            node_colors.append(color)

        # Draw
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=2000, alpha=0.9)
        nx.draw_networkx_labels(G, pos, font_size=8)
        nx.draw_networkx_edges(G, pos, edge_color="#666666", arrows=True, arrowsize=20)

        plt.title(f"Data Lineage: {self.graph.name}")
        plt.axis("off")
        plt.tight_layout()

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved plot to: {output_path}")
        else:
            plt.show()

        plt.close()
