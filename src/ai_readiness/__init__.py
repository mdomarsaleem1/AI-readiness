"""
AI Readiness - End-to-End Solution for Improving AI Readiness of Organizations

This package provides tools for:
1. Extracting database schema metadata (tables, columns)
2. Scraping codebases across systems
3. Creating embeddings and storing them in FAISS
4. AI-powered labeling of tables and columns using Gemini
5. Generating data lineage
"""

__version__ = "1.0.0"
__author__ = "AI Readiness Team"

from .config import Settings

__all__ = ["Settings", "__version__"]
