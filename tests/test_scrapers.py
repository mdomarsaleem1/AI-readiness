"""
Tests for code scrapers.
"""

import pytest
import tempfile
from pathlib import Path

from ai_readiness.scrapers.code_scraper import CodeScraper, EXTENSION_TO_LANGUAGE
from ai_readiness.scrapers.models import CodeChunk, CodeFile, ScrapedCodebase


class TestCodeScraper:
    """Tests for CodeScraper class."""

    @pytest.fixture
    def temp_codebase(self):
        """Create a temporary codebase for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create Python file
            python_file = tmpdir / "main.py"
            python_file.write_text('''
import os
from pathlib import Path

def get_users():
    """Fetch users from database."""
    query = "SELECT * FROM users WHERE active = 1"
    return execute_query(query)

class UserService:
    def __init__(self):
        self.table = "users"

    def get_by_id(self, user_id):
        return f"SELECT * FROM users WHERE id = {user_id}"
''')

            # Create SQL file
            sql_file = tmpdir / "queries.sql"
            sql_file.write_text('''
-- Get all orders
SELECT o.*, u.name
FROM orders o
JOIN users u ON o.user_id = u.id
WHERE o.status = 'active';

-- Insert new order
INSERT INTO orders (user_id, amount, status)
VALUES (1, 100.00, 'pending');
''')

            # Create subdirectory with JS file
            subdir = tmpdir / "src"
            subdir.mkdir()
            js_file = subdir / "api.js"
            js_file.write_text('''
const fetchProducts = async () => {
    const query = `SELECT * FROM products WHERE available = true`;
    return await db.execute(query);
};

export default fetchProducts;
''')

            yield tmpdir

    def test_scrape_codebase(self, temp_codebase):
        """Test scraping a codebase."""
        scraper = CodeScraper()
        result = scraper.scrape(temp_codebase)

        assert isinstance(result, ScrapedCodebase)
        assert result.total_files >= 3
        assert result.total_lines > 0

    def test_scrape_detects_languages(self, temp_codebase):
        """Test that scraper detects correct languages."""
        scraper = CodeScraper()
        result = scraper.scrape(temp_codebase)

        languages = {f.language for f in result.files}
        assert "python" in languages
        assert "sql" in languages
        assert "javascript" in languages

    def test_scrape_extracts_table_references(self, temp_codebase):
        """Test that scraper extracts table references from SQL."""
        scraper = CodeScraper()
        result = scraper.scrape(temp_codebase)

        all_tables = []
        for f in result.files:
            all_tables.extend(f.table_references)

        # Should find users, orders, products tables
        assert "users" in all_tables or any("user" in t.lower() for t in all_tables)

    def test_scrape_creates_chunks(self, temp_codebase):
        """Test that scraper creates code chunks."""
        scraper = CodeScraper(chunk_size=500)
        result = scraper.scrape(temp_codebase)

        total_chunks = sum(len(f.chunks) for f in result.files)
        assert total_chunks > 0

    def test_scrape_excludes_directories(self, temp_codebase):
        """Test that excluded directories are skipped."""
        # Create a node_modules directory
        node_modules = temp_codebase / "node_modules"
        node_modules.mkdir()
        (node_modules / "test.js").write_text("const x = 1;")

        scraper = CodeScraper(exclude_dirs=["node_modules"])
        result = scraper.scrape(temp_codebase)

        file_paths = [f.path for f in result.files]
        assert not any("node_modules" in p for p in file_paths)

    def test_scrape_filters_extensions(self, temp_codebase):
        """Test filtering by file extensions."""
        scraper = CodeScraper(file_extensions=[".py"])
        result = scraper.scrape(temp_codebase)

        for f in result.files:
            assert f.language == "python"

    def test_scrape_extracts_imports(self, temp_codebase):
        """Test extraction of import statements."""
        scraper = CodeScraper()
        result = scraper.scrape(temp_codebase)

        python_files = [f for f in result.files if f.language == "python"]
        if python_files:
            imports = python_files[0].imports
            assert "os" in imports or "pathlib" in imports


class TestCodeModels:
    """Tests for code scraper models."""

    def test_code_chunk_to_dict(self):
        """Test CodeChunk serialization."""
        chunk = CodeChunk(
            content="def hello(): pass",
            file_path="/test/file.py",
            start_line=1,
            end_line=1,
            chunk_index=0,
            language="python",
        )

        data = chunk.to_dict()
        assert data["content"] == "def hello(): pass"
        assert data["language"] == "python"

    def test_code_chunk_from_dict(self):
        """Test CodeChunk deserialization."""
        data = {
            "content": "SELECT * FROM users",
            "file_path": "/test/query.sql",
            "start_line": 1,
            "end_line": 1,
            "chunk_index": 0,
            "language": "sql",
            "chunk_type": "sql",
        }

        chunk = CodeChunk.from_dict(data)
        assert chunk.content == "SELECT * FROM users"
        assert chunk.language == "sql"

    def test_scraped_codebase_get_all_chunks(self):
        """Test getting all chunks from codebase."""
        chunk1 = CodeChunk(
            content="code1",
            file_path="/f1.py",
            start_line=1,
            end_line=1,
            chunk_index=0,
            language="python",
        )
        chunk2 = CodeChunk(
            content="code2",
            file_path="/f2.py",
            start_line=1,
            end_line=1,
            chunk_index=0,
            language="python",
        )

        from datetime import datetime
        file1 = CodeFile(
            path="/f1.py",
            content="code1",
            language="python",
            size_bytes=5,
            line_count=1,
            last_modified=datetime.now(),
            chunks=[chunk1],
        )
        file2 = CodeFile(
            path="/f2.py",
            content="code2",
            language="python",
            size_bytes=5,
            line_count=1,
            last_modified=datetime.now(),
            chunks=[chunk2],
        )

        codebase = ScrapedCodebase(
            root_path="/test",
            name="test",
            files=[file1, file2],
        )

        all_chunks = codebase.get_all_chunks()
        assert len(all_chunks) == 2


class TestLanguageDetection:
    """Tests for language detection."""

    def test_extension_mapping(self):
        """Test file extension to language mapping."""
        assert EXTENSION_TO_LANGUAGE[".py"] == "python"
        assert EXTENSION_TO_LANGUAGE[".sql"] == "sql"
        assert EXTENSION_TO_LANGUAGE[".js"] == "javascript"
        assert EXTENSION_TO_LANGUAGE[".ts"] == "typescript"
        assert EXTENSION_TO_LANGUAGE[".go"] == "go"
        assert EXTENSION_TO_LANGUAGE[".java"] == "java"
