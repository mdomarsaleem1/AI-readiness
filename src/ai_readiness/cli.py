"""
Command-line interface for AI Readiness.

Provides commands for:
- Extracting database schema
- Scraping codebases
- Building embeddings
- Labeling with AI
- Generating lineage
- Producing output
"""

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .config import Settings, get_settings
from .utils.logging import setup_logging

console = Console()
logger = logging.getLogger(__name__)


@click.group()
@click.option("--config", "-c", type=click.Path(exists=True), help="Path to config file")
@click.option("--log-level", default="INFO", help="Logging level")
@click.option("--log-file", type=click.Path(), help="Log file path")
@click.pass_context
def cli(ctx, config: Optional[str], log_level: str, log_file: Optional[str]):
    """AI Readiness - Improve AI readiness of your organization's data."""
    ctx.ensure_object(dict)

    # Setup logging
    setup_logging(level=log_level, log_file=log_file)

    # Load settings
    if config:
        ctx.obj["settings"] = Settings.from_yaml(config)
    else:
        ctx.obj["settings"] = get_settings()


@cli.command()
@click.option("--db-type", type=click.Choice(["postgresql", "mysql", "sqlite", "mssql"]), default="postgresql")
@click.option("--host", default="localhost", help="Database host")
@click.option("--port", default=5432, type=int, help="Database port")
@click.option("--database", "-d", required=True, help="Database name")
@click.option("--user", "-u", help="Database user")
@click.option("--password", "-p", help="Database password", hide_input=True)
@click.option("--schema", "-s", multiple=True, help="Schemas to extract (can specify multiple)")
@click.option("--output", "-o", type=click.Path(), default="output/schema.json", help="Output file path")
@click.option("--format", "-f", type=click.Choice(["json", "yaml", "csv"]), default="json")
@click.pass_context
def extract_schema(
    ctx,
    db_type: str,
    host: str,
    port: int,
    database: str,
    user: Optional[str],
    password: Optional[str],
    schema: tuple,
    output: str,
    format: str,
):
    """Extract database schema metadata."""
    from .db import SchemaExtractor
    from .output.formatters import get_formatter

    console.print(f"[bold blue]Extracting schema from {db_type} database: {database}[/bold blue]")

    # Build connection string
    if db_type == "sqlite":
        conn_string = f"sqlite:///{database}"
    else:
        if not user:
            user = click.prompt("Database user")
        if not password:
            password = click.prompt("Database password", hide_input=True)
        conn_string = f"{db_type}://{user}:{password}@{host}:{port}/{database}"

    try:
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("Extracting schema...", total=None)

            with SchemaExtractor(conn_string) as extractor:
                db_schema = extractor.extract_schema(
                    schemas=list(schema) if schema else None,
                    include_views=True,
                    include_stats=True,
                )

        console.print(f"[green]Extracted {len(db_schema.tables)} tables[/green]")

        # Save output
        formatter = get_formatter(format)
        output_path = formatter.save(db_schema, Path(output))
        console.print(f"[green]Saved schema to: {output_path}[/green]")

        # Show summary table
        _show_schema_summary(db_schema)

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise click.Abort()


@cli.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--extensions", "-e", multiple=True, help="File extensions to include")
@click.option("--exclude", "-x", multiple=True, help="Directories to exclude")
@click.option("--output", "-o", type=click.Path(), default="output/codebase.json", help="Output file path")
@click.pass_context
def scrape_code(ctx, path: str, extensions: tuple, exclude: tuple, output: str):
    """Scrape codebase from a directory."""
    from .scrapers import CodeScraper
    from .output.formatters import JSONFormatter

    console.print(f"[bold blue]Scraping codebase from: {path}[/bold blue]")

    try:
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("Scraping code...", total=None)

            scraper = CodeScraper(
                file_extensions=list(extensions) if extensions else None,
                exclude_dirs=list(exclude) if exclude else None,
            )
            codebase = scraper.scrape(path)

        console.print(f"[green]Scraped {codebase.total_files} files ({codebase.total_lines} lines)[/green]")

        # Save output
        formatter = JSONFormatter()
        output_path = formatter.save(codebase, Path(output))
        console.print(f"[green]Saved codebase to: {output_path}[/green]")

        # Show summary
        _show_codebase_summary(codebase)

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise click.Abort()


@cli.command()
@click.option("--schema", "-s", type=click.Path(exists=True), help="Schema JSON file")
@click.option("--codebase", "-c", type=click.Path(exists=True), help="Codebase JSON file")
@click.option("--api-key", envvar="GEMINI_API_KEY", help="Gemini API key")
@click.option("--index-path", default="data/embeddings/faiss.index", help="FAISS index path")
@click.option("--metadata-path", default="data/embeddings/metadata.json", help="Metadata path")
@click.option("--use-mock", is_flag=True, help="Use mock embedder for testing")
@click.pass_context
def build_embeddings(
    ctx,
    schema: Optional[str],
    codebase: Optional[str],
    api_key: Optional[str],
    index_path: str,
    metadata_path: str,
    use_mock: bool,
):
    """Build FAISS embeddings from schema and codebase."""
    from .embeddings import EmbeddingStore, GeminiEmbedder
    from .embeddings.gemini_embedder import MockEmbedder
    from .db.models import DatabaseSchema
    from .scrapers.models import ScrapedCodebase

    if not api_key and not use_mock:
        console.print("[red]Error: GEMINI_API_KEY required (or use --use-mock)[/red]")
        raise click.Abort()

    console.print("[bold blue]Building embeddings...[/bold blue]")

    try:
        # Create embedder
        if use_mock:
            embedder = MockEmbedder()
            console.print("[yellow]Using mock embedder for testing[/yellow]")
        else:
            embedder = GeminiEmbedder(api_key=api_key)

        # Create store
        store = EmbeddingStore(
            embedder=embedder,
            index_path=Path(index_path),
            metadata_path=Path(metadata_path),
        )

        items_to_embed = []

        # Load and process schema
        if schema:
            with open(schema) as f:
                schema_data = json.load(f)
            db_schema = DatabaseSchema.from_dict(schema_data)

            console.print(f"Processing {len(db_schema.tables)} tables...")
            for table in db_schema.tables:
                # Embed table description
                table_text = f"Table: {table.name}\nColumns: {', '.join([c.name for c in table.columns])}"
                items_to_embed.append((
                    table_text,
                    "schema",
                    f"{table.schema_name}.{table.name}",
                    {"table_name": table.name, "schema": table.schema_name},
                ))

        # Load and process codebase
        if codebase:
            with open(codebase) as f:
                codebase_data = json.load(f)
            scraped = ScrapedCodebase.from_dict(codebase_data)

            console.print(f"Processing {len(scraped.files)} files...")
            for code_file in scraped.files:
                for chunk in code_file.chunks:
                    items_to_embed.append((
                        chunk.content,
                        chunk.chunk_type,
                        code_file.relative_path,
                        {"language": code_file.language, "line": chunk.start_line},
                    ))

        # Add embeddings
        if items_to_embed:
            with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
                task = progress.add_task(f"Embedding {len(items_to_embed)} items...", total=None)
                store.add_batch(items_to_embed)

        # Save
        store.save()
        console.print(f"[green]Saved {store.size} embeddings to {index_path}[/green]")

        # Show stats
        stats = store.get_stats()
        console.print(f"Content types: {stats['content_types']}")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise click.Abort()


@cli.command()
@click.option("--schema", "-s", type=click.Path(exists=True), required=True, help="Schema JSON file")
@click.option("--api-key", envvar="GEMINI_API_KEY", help="Gemini API key")
@click.option("--embeddings-index", type=click.Path(exists=True), help="FAISS index path")
@click.option("--embeddings-metadata", type=click.Path(exists=True), help="Metadata path")
@click.option("--output", "-o", type=click.Path(), default="output/labeled_schema.json", help="Output file path")
@click.option("--use-mock", is_flag=True, help="Use mock labeler for testing")
@click.pass_context
def label_schema(
    ctx,
    schema: str,
    api_key: Optional[str],
    embeddings_index: Optional[str],
    embeddings_metadata: Optional[str],
    output: str,
    use_mock: bool,
):
    """Label schema tables and columns using AI."""
    from .labeling import LabelingEngine
    from .labeling.labeling_engine import MockLabelingEngine
    from .embeddings import EmbeddingStore
    from .embeddings.gemini_embedder import MockEmbedder, GeminiEmbedder
    from .db.models import DatabaseSchema
    from .output.formatters import JSONFormatter

    if not api_key and not use_mock:
        console.print("[red]Error: GEMINI_API_KEY required (or use --use-mock)[/red]")
        raise click.Abort()

    console.print("[bold blue]Labeling schema with AI...[/bold blue]")

    try:
        # Load schema
        with open(schema) as f:
            schema_data = json.load(f)
        db_schema = DatabaseSchema.from_dict(schema_data)

        # Load embeddings if available
        embedding_store = None
        if embeddings_index and embeddings_metadata:
            if use_mock:
                embedder = MockEmbedder()
            else:
                embedder = GeminiEmbedder(api_key=api_key)
            embedding_store = EmbeddingStore(
                embedder=embedder,
                index_path=Path(embeddings_index),
                metadata_path=Path(embeddings_metadata),
            )
            embedding_store.load()
            console.print(f"Loaded {embedding_store.size} embeddings for context")

        # Create labeling engine
        if use_mock:
            labeler = MockLabelingEngine()
            console.print("[yellow]Using mock labeler for testing[/yellow]")
        else:
            labeler = LabelingEngine(
                api_key=api_key,
                embedding_store=embedding_store,
            )

        # Label schema
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("Labeling schema...", total=len(db_schema.tables))
            labeler.label_schema(db_schema, include_code_context=embedding_store is not None)

        # Save output
        formatter = JSONFormatter()
        output_path = formatter.save(db_schema, Path(output))
        console.print(f"[green]Saved labeled schema to: {output_path}[/green]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise click.Abort()


@cli.command()
@click.option("--schema", "-s", type=click.Path(exists=True), required=True, help="Schema JSON file")
@click.option("--codebase", "-c", type=click.Path(exists=True), help="Codebase JSON file")
@click.option("--output", "-o", type=click.Path(), default="output/lineage", help="Output path (without extension)")
@click.option("--format", "-f", type=click.Choice(["json", "dot", "png", "svg"]), default="json", multiple=True)
@click.pass_context
def generate_lineage(ctx, schema: str, codebase: Optional[str], output: str, format: tuple):
    """Generate data lineage graph."""
    from .lineage import LineageAnalyzer, LineageVisualizer
    from .db.models import DatabaseSchema
    from .scrapers.models import ScrapedCodebase
    from .output.formatters import JSONFormatter

    console.print("[bold blue]Generating data lineage...[/bold blue]")

    try:
        # Load schema
        with open(schema) as f:
            schema_data = json.load(f)
        db_schema = DatabaseSchema.from_dict(schema_data)

        # Load codebase if available
        scraped_codebase = None
        if codebase:
            with open(codebase) as f:
                codebase_data = json.load(f)
            scraped_codebase = ScrapedCodebase.from_dict(codebase_data)

        # Analyze lineage
        analyzer = LineageAnalyzer(
            schema=db_schema,
            codebase=scraped_codebase,
        )

        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("Analyzing lineage...", total=None)
            graph = analyzer.analyze()

        console.print(f"[green]Built lineage graph with {len(graph.nodes)} nodes and {len(graph.edges)} edges[/green]")

        # Save in requested formats
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        for fmt in format:
            if fmt == "json":
                formatter = JSONFormatter()
                saved = formatter.save(graph, output_path.with_suffix(".json"))
                console.print(f"Saved JSON: {saved}")
            elif fmt == "dot":
                viz = LineageVisualizer(graph)
                saved = viz.save_dot(output_path.with_suffix(".dot"))
                console.print(f"Saved DOT: {saved}")
            elif fmt in ("png", "svg"):
                viz = LineageVisualizer(graph)
                saved = viz.render(output_path, format=fmt)
                console.print(f"Saved {fmt.upper()}: {saved}")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise click.Abort()


@cli.command()
@click.option("--schema", "-s", type=click.Path(exists=True), required=True, help="Labeled schema JSON file")
@click.option("--lineage", "-l", type=click.Path(exists=True), help="Lineage JSON file")
@click.option("--output", "-o", type=click.Path(), default="output/catalog", help="Output path")
@click.option("--format", "-f", type=click.Choice(["json", "yaml"]), default="json")
@click.option("--organization", default="default", help="Organization name")
@click.pass_context
def generate_catalog(ctx, schema: str, lineage: Optional[str], output: str, format: str, organization: str):
    """Generate machine-readable data catalog."""
    from .db.models import DatabaseSchema
    from .lineage.lineage_graph import LineageGraph
    from .output.catalog import DataCatalog

    console.print("[bold blue]Generating data catalog...[/bold blue]")

    try:
        # Load schema
        with open(schema) as f:
            schema_data = json.load(f)
        db_schema = DatabaseSchema.from_dict(schema_data)

        # Load lineage if available
        lineage_graph = None
        if lineage:
            with open(lineage) as f:
                lineage_data = json.load(f)
            lineage_graph = LineageGraph.from_dict(lineage_data)

        # Generate catalog
        catalog = DataCatalog(
            schema=db_schema,
            lineage=lineage_graph,
            organization=organization,
        )

        output_path = catalog.save(Path(output), format=format)
        console.print(f"[green]Saved data catalog to: {output_path}[/green]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise click.Abort()


@cli.command()
@click.pass_context
def run_pipeline(ctx):
    """Run the complete AI readiness pipeline interactively."""
    console.print("[bold blue]AI Readiness Pipeline[/bold blue]")
    console.print("This will guide you through the complete process.\n")

    # Step 1: Extract Schema
    console.print("[bold]Step 1: Database Schema Extraction[/bold]")
    has_db = click.confirm("Do you have a database to extract schema from?", default=True)

    if has_db:
        ctx.invoke(
            extract_schema,
            database=click.prompt("Database name"),
            output="output/schema.json",
        )

    # Step 2: Scrape Code
    console.print("\n[bold]Step 2: Code Scraping[/bold]")
    has_code = click.confirm("Do you have a codebase to scrape?", default=True)

    if has_code:
        code_path = click.prompt("Codebase path", default=".")
        ctx.invoke(scrape_code, path=code_path, output="output/codebase.json")

    # Step 3: Build Embeddings
    console.print("\n[bold]Step 3: Building Embeddings[/bold]")
    use_mock = click.confirm("Use mock embedder for testing?", default=True)

    ctx.invoke(
        build_embeddings,
        schema="output/schema.json" if has_db else None,
        codebase="output/codebase.json" if has_code else None,
        use_mock=use_mock,
    )

    # Step 4: AI Labeling
    if has_db:
        console.print("\n[bold]Step 4: AI Labeling[/bold]")
        ctx.invoke(
            label_schema,
            schema="output/schema.json",
            embeddings_index="data/embeddings/faiss.index",
            embeddings_metadata="data/embeddings/metadata.json",
            use_mock=use_mock,
        )

    # Step 5: Generate Lineage
    if has_db:
        console.print("\n[bold]Step 5: Generating Lineage[/bold]")
        ctx.invoke(
            generate_lineage,
            schema="output/labeled_schema.json",
            codebase="output/codebase.json" if has_code else None,
            format=("json", "dot"),
        )

    # Step 6: Generate Catalog
    if has_db:
        console.print("\n[bold]Step 6: Generating Data Catalog[/bold]")
        ctx.invoke(
            generate_catalog,
            schema="output/labeled_schema.json",
            lineage="output/lineage.json",
        )

    console.print("\n[bold green]Pipeline complete![/bold green]")
    console.print("Output files are in the 'output/' directory.")


def _show_schema_summary(schema):
    """Display schema summary table."""
    table = Table(title="Schema Summary")
    table.add_column("Table", style="cyan")
    table.add_column("Schema", style="magenta")
    table.add_column("Columns", justify="right")
    table.add_column("Rows", justify="right")

    for t in schema.tables[:20]:  # Limit rows
        table.add_row(
            t.name,
            t.schema_name,
            str(len(t.columns)),
            str(t.row_count) if t.row_count else "-",
        )

    if len(schema.tables) > 20:
        table.add_row("...", "...", "...", "...")

    console.print(table)


def _show_codebase_summary(codebase):
    """Display codebase summary table."""
    table = Table(title="Codebase Summary")
    table.add_column("Language", style="cyan")
    table.add_column("Files", justify="right")

    for lang, count in sorted(codebase.languages.items(), key=lambda x: -x[1]):
        table.add_row(lang, str(count))

    console.print(table)


def main():
    """Main entry point."""
    cli(obj={})


if __name__ == "__main__":
    main()
