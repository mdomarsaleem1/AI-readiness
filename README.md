# AI Readiness

End-to-end solution for improving AI readiness of organizations through automated metadata enrichment, code analysis, and data lineage generation.

## Features

- **Database Schema Extraction**: Extract tables, columns, relationships, and statistics from PostgreSQL, MySQL, SQLite, and SQL Server databases
- **Code Scraping**: Analyze codebases to identify SQL queries, table references, and data transformations
- **FAISS Embedding Store**: Store code and schema embeddings using Google Gemini for semantic search
- **AI-Powered Labeling**: Use Gemini LLM to generate human-readable labels, descriptions, and classifications for tables and columns
- **Data Lineage**: Build and visualize data flow graphs showing how data moves through your systems
- **Machine-Readable Catalog**: Generate comprehensive data catalogs in JSON/YAML format

## Architecture

```
+------------------+     +------------------+     +------------------+
|   Database       |     |   Codebase       |     |   Gemini AI      |
|   (Schema)       |     |   (Files)        |     |   (Embeddings)   |
+--------+---------+     +--------+---------+     +--------+---------+
         |                        |                        |
         v                        v                        v
+--------+---------+     +--------+---------+     +--------+---------+
| Schema Extractor |     | Code Scraper     |     | FAISS Store      |
+--------+---------+     +--------+---------+     +--------+---------+
         |                        |                        |
         +------------------------+------------------------+
                                  |
                                  v
                    +-------------+--------------+
                    |     AI Labeling Engine     |
                    |       (Gemini LLM)         |
                    +-------------+--------------+
                                  |
                    +-------------+--------------+
                    |    Lineage Analyzer        |
                    +-------------+--------------+
                                  |
                    +-------------+--------------+
                    |    Data Catalog Output     |
                    +----------------------------+
```

## Installation

### From Source

```bash
# Clone the repository
git clone https://github.com/mdomarsaleem1/AI-readiness.git
cd AI-readiness

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install with all dependencies
pip install -e ".[all]"

# Or install with specific database support
pip install -e ".[postgresql]"
pip install -e ".[mysql]"
```

### Using pip

```bash
pip install ai-readiness[all]
```

## Quick Start

### 1. Setup Configuration

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings
# IMPORTANT: Add your Gemini API key
```

### 2. Run the Interactive Pipeline

```bash
ai-readiness run-pipeline
```

### 3. Or Run Individual Commands

```bash
# Extract schema from database
ai-readiness extract-schema \
    --db-type postgresql \
    --host localhost \
    --database mydb \
    --user myuser \
    --output output/schema.json

# Scrape codebase
ai-readiness scrape-code ./my-project \
    --output output/codebase.json

# Build embeddings (use --use-mock for testing without API)
ai-readiness build-embeddings \
    --schema output/schema.json \
    --codebase output/codebase.json \
    --use-mock

# Label schema with AI
ai-readiness label-schema \
    --schema output/schema.json \
    --embeddings-index data/embeddings/faiss.index \
    --embeddings-metadata data/embeddings/metadata.json \
    --use-mock

# Generate lineage
ai-readiness generate-lineage \
    --schema output/labeled_schema.json \
    --codebase output/codebase.json \
    --format json --format png

# Generate data catalog
ai-readiness generate-catalog \
    --schema output/labeled_schema.json \
    --lineage output/lineage.json
```

## Usage Examples

### Python API

```python
from ai_readiness.db import SchemaExtractor
from ai_readiness.scrapers import CodeScraper
from ai_readiness.embeddings import EmbeddingStore, GeminiEmbedder
from ai_readiness.labeling import LabelingEngine
from ai_readiness.lineage import LineageAnalyzer, LineageVisualizer
from ai_readiness.output import DataCatalog

# 1. Extract database schema
with SchemaExtractor("postgresql://user:pass@localhost/mydb") as extractor:
    schema = extractor.extract_schema()

# 2. Scrape codebase
scraper = CodeScraper()
codebase = scraper.scrape("./my-project")

# 3. Build embeddings
embedder = GeminiEmbedder(api_key="your-api-key")
store = EmbeddingStore(embedder)

# Add code chunks to store
for file in codebase.files:
    for chunk in file.chunks:
        store.add(chunk.content, "code", file.path)

# 4. Label with AI
labeler = LabelingEngine(api_key="your-api-key", embedding_store=store)
labeled_schema = labeler.label_schema(schema)

# 5. Generate lineage
analyzer = LineageAnalyzer(schema=labeled_schema, codebase=codebase)
lineage = analyzer.analyze()

# Visualize
viz = LineageVisualizer(lineage)
viz.render("output/lineage", format="png")

# 6. Generate catalog
catalog = DataCatalog(schema=labeled_schema, lineage=lineage)
catalog.save("output/catalog.json")
```

### Testing Without API Keys

Use mock implementations for testing:

```python
from ai_readiness.embeddings.gemini_embedder import MockEmbedder
from ai_readiness.labeling.labeling_engine import MockLabelingEngine

# Mock embedder (generates random embeddings)
embedder = MockEmbedder()

# Mock labeler (generates placeholder labels)
labeler = MockLabelingEngine()
```

## Output Formats

### Schema JSON

```json
{
  "database_name": "mydb",
  "database_type": "postgresql",
  "tables": [
    {
      "name": "customers",
      "schema_name": "public",
      "ai_label": "Customer Information",
      "ai_description": "Stores customer profile and contact information",
      "ai_domain": "customer",
      "columns": [
        {
          "name": "email",
          "data_type": "VARCHAR(255)",
          "ai_label": "Email Address",
          "ai_semantic_type": "email",
          "ai_pii_classification": "medium"
        }
      ]
    }
  ]
}
```

### Data Catalog

```json
{
  "catalog_version": "1.0",
  "summary": {
    "total_tables": 25,
    "total_columns": 150,
    "pii_columns": 12,
    "domains": {
      "customer": 5,
      "order": 8,
      "product": 12
    }
  },
  "datasets": [...],
  "glossary": {...},
  "lineage": {...},
  "data_quality": {...}
}
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GEMINI_API_KEY` | Google Gemini API key | Required |
| `DB_TYPE` | Database type | postgresql |
| `DB_HOST` | Database host | localhost |
| `DB_PORT` | Database port | 5432 |
| `DB_NAME` | Database name | - |
| `DB_USER` | Database user | - |
| `DB_PASSWORD` | Database password | - |
| `LOG_LEVEL` | Logging level | INFO |

### YAML Configuration

See `configs/example_config.yaml` for a complete configuration example.

## Supported Databases

| Database | Connection String Format |
|----------|-------------------------|
| PostgreSQL | `postgresql://user:pass@host:5432/db` |
| MySQL | `mysql+pymysql://user:pass@host:3306/db` |
| SQLite | `sqlite:///path/to/database.db` |
| SQL Server | `mssql+pyodbc://user:pass@host:1433/db` |

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Format code
black src tests
isort src tests

# Type checking
mypy src
```

## Project Structure

```
AI-readiness/
├── src/
│   └── ai_readiness/
│       ├── db/              # Database schema extraction
│       ├── scrapers/        # Code scraping
│       ├── embeddings/      # FAISS + Gemini embeddings
│       ├── labeling/        # AI labeling engine
│       ├── lineage/         # Data lineage analysis
│       ├── output/          # Output formatters
│       ├── utils/           # Utilities
│       ├── cli.py           # CLI interface
│       └── config.py        # Configuration
├── tests/                   # Test files
├── configs/                 # Example configurations
├── data/                    # Data storage
├── output/                  # Generated outputs
└── docs/                    # Documentation
```

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please read our contributing guidelines before submitting PRs.

## Support

- Create an issue for bug reports or feature requests
- Check existing issues before creating new ones
