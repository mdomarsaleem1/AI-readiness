"""
Helper utility functions.
"""

import re
from typing import Optional


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Text to split
        chunk_size: Maximum size of each chunk
        overlap: Overlap between chunks

    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Try to end at a sentence boundary
        if end < len(text):
            # Look for sentence ending
            for delim in [". ", ".\n", ";\n", "\n\n"]:
                last_delim = text.rfind(delim, start, end)
                if last_delim > start + chunk_size // 2:
                    end = last_delim + len(delim)
                    break

        chunk = text[start:end]
        chunks.append(chunk)

        # Move start with overlap
        start = end - overlap
        if start >= len(text) - overlap:
            break

    return chunks


def clean_table_name(name: str) -> str:
    """
    Clean table name for display.

    Args:
        name: Raw table name

    Returns:
        Cleaned name
    """
    # Remove common prefixes
    prefixes = ["tbl_", "t_", "tb_", "dim_", "fact_", "stg_", "raw_"]
    name_lower = name.lower()

    for prefix in prefixes:
        if name_lower.startswith(prefix):
            name = name[len(prefix):]
            break

    # Convert to title case
    # Handle snake_case
    name = name.replace("_", " ")

    # Handle camelCase
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)

    return name.title()


def clean_column_name(name: str) -> str:
    """
    Clean column name for display.

    Args:
        name: Raw column name

    Returns:
        Cleaned name
    """
    # Remove common prefixes/suffixes
    prefixes = ["col_", "c_", "fk_", "pk_"]
    suffixes = ["_id", "_fk", "_pk", "_cd", "_dt"]

    name_lower = name.lower()

    for prefix in prefixes:
        if name_lower.startswith(prefix):
            name = name[len(prefix):]
            name_lower = name.lower()
            break

    for suffix in suffixes:
        if name_lower.endswith(suffix):
            name = name[:-len(suffix)]
            break

    # Convert to readable format
    name = name.replace("_", " ")
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)

    return name.title()


# PII detection patterns
PII_PATTERNS = {
    "email": {
        "pattern": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
        "level": "medium",
    },
    "phone": {
        "pattern": re.compile(r"\b(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
        "level": "medium",
    },
    "ssn": {
        "pattern": re.compile(r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b"),
        "level": "high",
    },
    "credit_card": {
        "pattern": re.compile(r"\b(?:\d{4}[-.\s]?){3}\d{4}\b"),
        "level": "high",
    },
    "ip_address": {
        "pattern": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        "level": "low",
    },
}

# Column name patterns that suggest PII
PII_COLUMN_PATTERNS = {
    "high": [
        r"ssn", r"social_security", r"passport", r"driver_license",
        r"credit_card", r"card_number", r"cvv", r"pin",
    ],
    "medium": [
        r"email", r"phone", r"mobile", r"address", r"street",
        r"city", r"state", r"zip", r"postal", r"country",
        r"first_name", r"last_name", r"full_name", r"birth",
        r"salary", r"income", r"bank", r"account",
    ],
    "low": [
        r"age", r"gender", r"preference", r"ip_address", r"user_agent",
    ],
}


def detect_pii_patterns(
    text: str,
    include_column_check: bool = False,
    column_name: Optional[str] = None,
) -> dict[str, list[str]]:
    """
    Detect potential PII patterns in text.

    Args:
        text: Text to analyze
        include_column_check: Check column name for PII indicators
        column_name: Column name to check

    Returns:
        Dictionary of detected PII types and matches
    """
    detected = {}

    # Check text content
    for pii_type, config in PII_PATTERNS.items():
        matches = config["pattern"].findall(text)
        if matches:
            detected[pii_type] = {
                "matches": matches[:5],  # Limit samples
                "count": len(matches),
                "level": config["level"],
            }

    # Check column name
    if include_column_check and column_name:
        col_lower = column_name.lower()

        for level, patterns in PII_COLUMN_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, col_lower):
                    detected[f"column_indicator_{pattern}"] = {
                        "matches": [column_name],
                        "count": 1,
                        "level": level,
                    }
                    break

    return detected


def get_pii_level(detected_pii: dict[str, dict]) -> str:
    """
    Get overall PII level from detected patterns.

    Args:
        detected_pii: Output from detect_pii_patterns

    Returns:
        Overall PII level: none, low, medium, high
    """
    if not detected_pii:
        return "none"

    levels = [v.get("level", "low") for v in detected_pii.values()]

    if "high" in levels:
        return "high"
    if "medium" in levels:
        return "medium"
    if "low" in levels:
        return "low"

    return "none"


def sanitize_for_json(obj):
    """
    Sanitize object for JSON serialization.

    Args:
        obj: Object to sanitize

    Returns:
        JSON-serializable object
    """
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    elif hasattr(obj, "to_dict"):
        return obj.to_dict()
    elif hasattr(obj, "__dict__"):
        return sanitize_for_json(obj.__dict__)
    else:
        try:
            import json
            json.dumps(obj)
            return obj
        except TypeError:
            return str(obj)
