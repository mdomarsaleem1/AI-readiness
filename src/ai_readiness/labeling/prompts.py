"""
Prompt templates for AI labeling using Gemini.
"""


class PromptTemplates:
    """Collection of prompt templates for various labeling tasks."""

    TABLE_LABELING = """You are a data catalog expert helping to create machine-readable documentation for database tables.

Given the following table information and code context, provide:
1. A human-readable label/name for the table
2. A clear description of what this table stores
3. The business domain this table belongs to (e.g., customer, order, product, finance, hr)
4. Data classification level (public, internal, confidential, restricted)

## Table Information
- Table Name: {table_name}
- Schema: {schema_name}
- Columns: {columns}
- Primary Keys: {primary_keys}
- Row Count: {row_count}
- Existing Comment: {comment}

## Code Context (how this table is used in the codebase)
{code_context}

## Response Format (respond in valid JSON only):
{{
    "ai_label": "Human-readable table name",
    "ai_description": "Clear description of what this table stores and its purpose",
    "ai_domain": "business_domain",
    "ai_data_classification": "classification_level"
}}
"""

    COLUMN_LABELING = """You are a data catalog expert helping to create machine-readable documentation for database columns.

Given the following column information and code context, provide:
1. A human-readable label for the column
2. A description of what this column represents
3. The semantic type (e.g., email, phone, date, currency, identifier, name, address, etc.)
4. PII classification (none, low, medium, high)

## Column Information
- Column Name: {column_name}
- Table: {table_name}
- Data Type: {data_type}
- Is Nullable: {is_nullable}
- Is Primary Key: {is_primary_key}
- Is Foreign Key: {is_foreign_key}
- Default Value: {default_value}
- Existing Comment: {comment}

## Table Context
- Table Description: {table_description}
- Other Columns in Table: {other_columns}

## Code Context (how this column is used in the codebase)
{code_context}

## Response Format (respond in valid JSON only):
{{
    "ai_label": "Human-readable column name",
    "ai_description": "Description of what this column represents",
    "ai_semantic_type": "semantic_type",
    "ai_pii_classification": "pii_level"
}}
"""

    BATCH_TABLE_LABELING = """You are a data catalog expert. Analyze these database tables and provide labels and descriptions for each.

## Tables to Label
{tables_info}

## Code Context
{code_context}

## Response Format (respond in valid JSON array only):
[
    {{
        "table_name": "original_table_name",
        "ai_label": "Human-readable table name",
        "ai_description": "Clear description",
        "ai_domain": "business_domain",
        "ai_data_classification": "classification_level"
    }},
    ...
]
"""

    BATCH_COLUMN_LABELING = """You are a data catalog expert. Analyze these database columns and provide labels for each.

## Columns to Label
{columns_info}

## Code Context
{code_context}

## Response Format (respond in valid JSON array only):
[
    {{
        "table_name": "table_name",
        "column_name": "original_column_name",
        "ai_label": "Human-readable column name",
        "ai_description": "Description of what this column represents",
        "ai_semantic_type": "semantic_type",
        "ai_pii_classification": "pii_level"
    }},
    ...
]
"""

    RELATIONSHIP_ANALYSIS = """You are a data modeling expert. Analyze these database relationships and provide insights.

## Relationships
{relationships}

## Schema Context
{schema_context}

## Code Context
{code_context}

Provide analysis of:
1. Relationship patterns (one-to-one, one-to-many, many-to-many)
2. Any potential data quality issues
3. Suggestions for improving the data model

## Response Format (respond in valid JSON only):
{{
    "relationships": [
        {{
            "name": "relationship_name",
            "type": "relationship_type",
            "description": "What this relationship represents",
            "confidence": 0.0-1.0
        }}
    ],
    "data_quality_issues": ["issue1", "issue2"],
    "improvement_suggestions": ["suggestion1", "suggestion2"]
}}
"""

    DATA_LINEAGE = """You are a data lineage expert. Analyze the code and identify data flow patterns.

## Source Table/Column
- Table: {source_table}
- Column: {source_column} (if applicable)

## Code Context
{code_context}

## SQL Queries Found
{sql_queries}

Identify:
1. Where this data comes from (sources)
2. What transformations are applied
3. Where this data flows to (targets)
4. Any data quality checks or validations

## Response Format (respond in valid JSON only):
{{
    "sources": [
        {{
            "type": "table|file|api|other",
            "name": "source_name",
            "confidence": 0.0-1.0
        }}
    ],
    "transformations": [
        {{
            "description": "What transformation is applied",
            "code_reference": "file:line or function name"
        }}
    ],
    "targets": [
        {{
            "type": "table|file|api|report|other",
            "name": "target_name",
            "confidence": 0.0-1.0
        }}
    ],
    "validations": ["validation1", "validation2"]
}}
"""

    SEMANTIC_TYPE_DETECTION = """Analyze the column name and sample values to determine the semantic type.

Column: {column_name}
Data Type: {data_type}
Sample Values: {sample_values}

Choose the most appropriate semantic type from:
- identifier (ID, UUID, primary key)
- name (person name, company name)
- email
- phone
- address
- date
- datetime
- timestamp
- currency
- percentage
- count
- flag (boolean)
- status
- code (enum, category code)
- description
- url
- ip_address
- json
- other

Respond with just the semantic type name.
"""

    PII_DETECTION = """Analyze if this column likely contains Personally Identifiable Information (PII).

Column: {column_name}
Table: {table_name}
Data Type: {data_type}
Description: {description}

PII Categories:
- HIGH: Direct identifiers (SSN, passport, driver license, credit card)
- MEDIUM: Contact info (email, phone, address), financial data
- LOW: Demographic info (age range, gender, preferences)
- NONE: Non-personal data (product info, timestamps, system data)

Respond with JSON:
{{
    "pii_level": "none|low|medium|high",
    "pii_types": ["list of specific PII types if any"],
    "reasoning": "Brief explanation"
}}
"""
