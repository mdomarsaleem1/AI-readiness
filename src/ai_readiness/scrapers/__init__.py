"""
Code scraper module for fetching codebase across systems.

Provides tools to scrape code from:
- Local file systems
- Git repositories
- Remote URLs
"""

from .code_scraper import CodeScraper
from .models import CodeFile, CodeChunk, ScrapedCodebase
from .git_scraper import GitScraper

__all__ = [
    "CodeScraper",
    "CodeFile",
    "CodeChunk",
    "ScrapedCodebase",
    "GitScraper",
]
