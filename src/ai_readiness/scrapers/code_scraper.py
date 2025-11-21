"""
Code scraper for extracting code from file systems.

Extracts code files, parses metadata, and creates chunks for embedding.
"""

import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from .models import CodeChunk, CodeFile, ScrapedCodebase

logger = logging.getLogger(__name__)


# Language detection mapping
EXTENSION_TO_LANGUAGE = {
    ".py": "python",
    ".pyw": "python",
    ".sql": "sql",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".scala": "scala",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".swift": "swift",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".r": "r",
    ".R": "r",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "zsh",
    ".pl": "perl",
    ".pm": "perl",
    ".lua": "lua",
    ".groovy": "groovy",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".xml": "xml",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
    ".less": "less",
}

# SQL patterns for detecting table references
SQL_TABLE_PATTERNS = [
    r"(?:FROM|JOIN|INTO|UPDATE|TABLE)\s+[`\"\[]?(\w+)[`\"\]]?",
    r"(?:from|join|into|update|table)\s+[`\"\[]?(\w+)[`\"\]]?",
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"\[]?(\w+)[`\"\]]?",
    r"DROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?[`\"\[]?(\w+)[`\"\]]?",
    r"ALTER\s+TABLE\s+[`\"\[]?(\w+)[`\"\]]?",
    r"TRUNCATE\s+(?:TABLE\s+)?[`\"\[]?(\w+)[`\"\]]?",
]


class CodeScraper:
    """Scrape code from local file system."""

    def __init__(
        self,
        file_extensions: Optional[list[str]] = None,
        exclude_dirs: Optional[list[str]] = None,
        max_file_size_kb: int = 500,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        """
        Initialize code scraper.

        Args:
            file_extensions: List of file extensions to include (e.g., ['.py', '.sql'])
            exclude_dirs: List of directories to exclude
            max_file_size_kb: Maximum file size in KB to process
            chunk_size: Size of code chunks in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.file_extensions = file_extensions or list(EXTENSION_TO_LANGUAGE.keys())
        self.exclude_dirs = set(exclude_dirs or [
            "node_modules", ".git", "__pycache__", "venv", ".venv",
            "build", "dist", ".tox", ".nox", "eggs", ".eggs",
            "target", "out", "bin", "obj", ".idea", ".vscode",
        ])
        self.max_file_size_bytes = max_file_size_kb * 1024
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def scrape(self, root_path: str | Path) -> ScrapedCodebase:
        """
        Scrape codebase from root path.

        Args:
            root_path: Root directory to scrape

        Returns:
            ScrapedCodebase object with all files and metadata
        """
        root_path = Path(root_path).resolve()
        if not root_path.exists():
            raise FileNotFoundError(f"Path does not exist: {root_path}")

        logger.info(f"Starting code scrape from: {root_path}")

        codebase = ScrapedCodebase(
            root_path=str(root_path),
            name=root_path.name,
        )

        languages: dict[str, int] = {}
        total_lines = 0
        total_size = 0

        for file_path in self._iter_files(root_path):
            try:
                code_file = self._process_file(file_path, root_path)
                if code_file:
                    codebase.files.append(code_file)
                    total_lines += code_file.line_count
                    total_size += code_file.size_bytes
                    languages[code_file.language] = languages.get(code_file.language, 0) + 1
            except Exception as e:
                logger.warning(f"Error processing {file_path}: {e}")

        codebase.total_files = len(codebase.files)
        codebase.total_lines = total_lines
        codebase.total_size_bytes = total_size
        codebase.languages = languages

        logger.info(
            f"Scraped {codebase.total_files} files, "
            f"{codebase.total_lines} lines, "
            f"{codebase.total_size_bytes / 1024:.1f} KB"
        )

        return codebase

    def _iter_files(self, root_path: Path):
        """Iterate over files in directory tree."""
        for dirpath, dirnames, filenames in os.walk(root_path):
            # Filter out excluded directories
            dirnames[:] = [d for d in dirnames if d not in self.exclude_dirs]

            for filename in filenames:
                file_path = Path(dirpath) / filename
                ext = file_path.suffix.lower()

                if ext in self.file_extensions:
                    if file_path.stat().st_size <= self.max_file_size_bytes:
                        yield file_path

    def _process_file(self, file_path: Path, root_path: Path) -> Optional[CodeFile]:
        """Process a single file and extract metadata."""
        try:
            stat = file_path.stat()
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            logger.debug(f"Could not read file {file_path}: {e}")
            return None

        language = EXTENSION_TO_LANGUAGE.get(file_path.suffix.lower(), "unknown")
        line_count = content.count("\n") + 1

        code_file = CodeFile(
            path=str(file_path),
            content=content,
            language=language,
            size_bytes=stat.st_size,
            line_count=line_count,
            last_modified=datetime.fromtimestamp(stat.st_mtime),
            relative_path=str(file_path.relative_to(root_path)),
        )

        # Parse file-specific metadata
        self._parse_imports(code_file)
        self._parse_definitions(code_file)
        self._parse_sql_references(code_file)

        # Create chunks for embedding
        code_file.chunks = self._create_chunks(code_file)

        return code_file

    def _parse_imports(self, code_file: CodeFile):
        """Parse import statements from code."""
        content = code_file.content
        imports = []

        if code_file.language == "python":
            # Python imports
            import_patterns = [
                r"^import\s+(\S+)",
                r"^from\s+(\S+)\s+import",
            ]
            for pattern in import_patterns:
                imports.extend(re.findall(pattern, content, re.MULTILINE))

        elif code_file.language in ("javascript", "typescript"):
            # JavaScript/TypeScript imports
            import_patterns = [
                r"import\s+.*?\s+from\s+['\"](.+?)['\"]",
                r"require\(['\"](.+?)['\"]\)",
            ]
            for pattern in import_patterns:
                imports.extend(re.findall(pattern, content))

        elif code_file.language == "java":
            # Java imports
            imports.extend(re.findall(r"^import\s+([^;]+);", content, re.MULTILINE))

        elif code_file.language == "go":
            # Go imports
            imports.extend(re.findall(r"import\s+\"(.+?)\"", content))
            # Multi-line imports
            multi_imports = re.findall(r"import\s+\((.*?)\)", content, re.DOTALL)
            for block in multi_imports:
                imports.extend(re.findall(r"\"(.+?)\"", block))

        code_file.imports = list(set(imports))

    def _parse_definitions(self, code_file: CodeFile):
        """Parse function and class definitions."""
        content = code_file.content
        functions = []
        classes = []

        if code_file.language == "python":
            functions = re.findall(r"^def\s+(\w+)\s*\(", content, re.MULTILINE)
            classes = re.findall(r"^class\s+(\w+)\s*[:\(]", content, re.MULTILINE)

        elif code_file.language in ("javascript", "typescript"):
            functions = re.findall(
                r"(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?(?:function|\([^)]*\)\s*=>))",
                content
            )
            functions = [f[0] or f[1] for f in functions if f[0] or f[1]]
            classes = re.findall(r"class\s+(\w+)", content)

        elif code_file.language == "java":
            functions = re.findall(
                r"(?:public|private|protected|static|\s)+[\w<>\[\]]+\s+(\w+)\s*\([^)]*\)\s*(?:throws\s+[\w,\s]+)?\s*\{",
                content
            )
            classes = re.findall(r"(?:public|private|protected)?\s*class\s+(\w+)", content)

        elif code_file.language == "go":
            functions = re.findall(r"func\s+(?:\([^)]+\)\s+)?(\w+)\s*\(", content)

        code_file.functions = list(set(functions))
        code_file.classes = list(set(classes))

    def _parse_sql_references(self, code_file: CodeFile):
        """Parse SQL table references from code."""
        content = code_file.content
        tables = set()
        sql_queries = []

        # Direct SQL files
        if code_file.language == "sql":
            for pattern in SQL_TABLE_PATTERNS:
                tables.update(re.findall(pattern, content, re.IGNORECASE))
            # Store entire file as SQL query context
            sql_queries.append(content[:5000])  # Limit size

        else:
            # Embedded SQL in other languages
            # Look for SQL strings
            sql_string_patterns = [
                r'"""(.*?)"""',  # Triple-quoted Python
                r"'''(.*?)'''",  # Triple-quoted Python
                r'`([^`]*(?:SELECT|INSERT|UPDATE|DELETE|CREATE|DROP)[^`]*)`',  # Template literals
                r'"([^"]*(?:SELECT|INSERT|UPDATE|DELETE|CREATE|DROP)[^"]*)"',  # Double-quoted
                r"'([^']*(?:SELECT|INSERT|UPDATE|DELETE|CREATE|DROP)[^']*)'",  # Single-quoted
            ]

            for pattern in sql_string_patterns:
                matches = re.findall(pattern, content, re.IGNORECASE | re.DOTALL)
                for match in matches:
                    if any(kw in match.upper() for kw in ["SELECT", "INSERT", "UPDATE", "DELETE", "CREATE"]):
                        sql_queries.append(match[:2000])  # Limit size
                        for table_pattern in SQL_TABLE_PATTERNS:
                            tables.update(re.findall(table_pattern, match, re.IGNORECASE))

        # Filter out SQL keywords mistakenly captured
        sql_keywords = {"select", "from", "where", "and", "or", "join", "on", "as", "in", "set", "values"}
        code_file.table_references = [t for t in tables if t.lower() not in sql_keywords]
        code_file.sql_queries = sql_queries[:50]  # Limit number of queries stored

    def _create_chunks(self, code_file: CodeFile) -> list[CodeChunk]:
        """Create chunks from code file for embedding."""
        chunks = []
        content = code_file.content
        lines = content.split("\n")

        # Strategy: chunk by logical units first (functions, classes), then by size
        if code_file.language in ("python", "javascript", "typescript", "java", "go"):
            chunks = self._create_semantic_chunks(code_file, lines)
        else:
            chunks = self._create_size_chunks(code_file, lines)

        return chunks

    def _create_semantic_chunks(
        self, code_file: CodeFile, lines: list[str]
    ) -> list[CodeChunk]:
        """Create chunks based on semantic boundaries (functions, classes)."""
        chunks = []
        chunk_index = 0

        # Find function and class boundaries
        boundaries = []

        if code_file.language == "python":
            for i, line in enumerate(lines):
                if re.match(r"^(def|class|async\s+def)\s+", line):
                    boundaries.append(i)
        elif code_file.language in ("javascript", "typescript"):
            for i, line in enumerate(lines):
                if re.match(r"^(function|class|const|let|var|export|async)\s+", line.strip()):
                    boundaries.append(i)
        elif code_file.language == "java":
            for i, line in enumerate(lines):
                if re.match(r"^\s*(public|private|protected|class|interface|enum)\s+", line):
                    boundaries.append(i)
        elif code_file.language == "go":
            for i, line in enumerate(lines):
                if re.match(r"^(func|type)\s+", line):
                    boundaries.append(i)

        if not boundaries:
            return self._create_size_chunks(code_file, lines)

        # Add start and end
        boundaries = [0] + boundaries + [len(lines)]

        # Create chunks from boundaries
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]

            chunk_content = "\n".join(lines[start:end])

            # Skip very small chunks
            if len(chunk_content.strip()) < 50:
                continue

            # Split large chunks
            if len(chunk_content) > self.chunk_size * 2:
                sub_chunks = self._split_large_chunk(
                    chunk_content, start, code_file, chunk_index
                )
                chunks.extend(sub_chunks)
                chunk_index += len(sub_chunks)
            else:
                chunk = CodeChunk(
                    content=chunk_content,
                    file_path=code_file.path,
                    start_line=start + 1,
                    end_line=end,
                    chunk_index=chunk_index,
                    language=code_file.language,
                    chunk_type="code",
                )
                chunks.append(chunk)
                chunk_index += 1

        return chunks

    def _create_size_chunks(
        self, code_file: CodeFile, lines: list[str]
    ) -> list[CodeChunk]:
        """Create fixed-size chunks with overlap."""
        chunks = []
        chunk_index = 0
        content = code_file.content

        start = 0
        while start < len(content):
            end = min(start + self.chunk_size, len(content))

            # Try to end at a line boundary
            if end < len(content):
                newline_pos = content.rfind("\n", start, end)
                if newline_pos > start:
                    end = newline_pos + 1

            chunk_content = content[start:end]

            # Calculate line numbers
            start_line = content[:start].count("\n") + 1
            end_line = start_line + chunk_content.count("\n")

            chunk = CodeChunk(
                content=chunk_content,
                file_path=code_file.path,
                start_line=start_line,
                end_line=end_line,
                chunk_index=chunk_index,
                language=code_file.language,
                chunk_type="code",
            )
            chunks.append(chunk)
            chunk_index += 1

            # Move start with overlap
            start = end - self.chunk_overlap
            if start >= len(content) - self.chunk_overlap:
                break

        return chunks

    def _split_large_chunk(
        self,
        content: str,
        base_line: int,
        code_file: CodeFile,
        start_index: int,
    ) -> list[CodeChunk]:
        """Split a large chunk into smaller pieces."""
        chunks = []
        lines = content.split("\n")

        start = 0
        while start < len(lines):
            end = start + (self.chunk_size // 50)  # Approximate lines per chunk
            end = min(end, len(lines))

            chunk_lines = lines[start:end]
            chunk_content = "\n".join(chunk_lines)

            chunk = CodeChunk(
                content=chunk_content,
                file_path=code_file.path,
                start_line=base_line + start + 1,
                end_line=base_line + end,
                chunk_index=start_index + len(chunks),
                language=code_file.language,
                chunk_type="code",
            )
            chunks.append(chunk)

            start = end

        return chunks


def scrape_directory(
    path: str | Path,
    extensions: Optional[list[str]] = None,
    exclude_dirs: Optional[list[str]] = None,
) -> ScrapedCodebase:
    """Convenience function to scrape a directory."""
    scraper = CodeScraper(
        file_extensions=extensions,
        exclude_dirs=exclude_dirs,
    )
    return scraper.scrape(path)
