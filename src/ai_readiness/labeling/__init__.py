"""
AI Labeling module using Gemini LLM.

Provides AI-powered labeling of tables, columns, and metadata enrichment
using code context from the embedding store.
"""

from .labeling_engine import LabelingEngine
from .prompts import PromptTemplates

__all__ = [
    "LabelingEngine",
    "PromptTemplates",
]
