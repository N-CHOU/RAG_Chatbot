"""
config.py — all configuration in one place, loaded from environment / .env file.
No Colab dependencies. No hardcoded secrets.
"""
import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    groq_api_key:    str
    source_data_dir: str = "./support_docs"
    chroma_db_path:  str = "./chroma_db"
    ticket_db_path:  str = "./tickets.db"
    host:            str = "0.0.0.0"
    port:            int = 8000

    # LLM — keeping Groq / Llama as requested
    llm_model:       str = "llama-3.3-70b-versatile"
    llm_temperature: float = 0.2

    # Embedding
    embedding_model: str = "all-mpnet-base-v2"
    collection_name: str = "iris_support_docs"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

# IRIS Carbon platform modules (used for ticket routing)
IRIS_MODULES = [
    "ESG Data Hub",
    "Materiality Assessment",
    "Emission Calculator",
    "Value Chain",
    "Reports",
    "Settings",
    "General",
]

# Agent assignment per module
ROUTING_RULES = {
    "ESG Data Hub":           "Anna",
    "Materiality Assessment": "Bob",
    "Emission Calculator":    "Charlie",
    "Value Chain":            "Daniel",
    "Reports":                "Elliot",
    "Settings":               "Flora",
    "General":                "Greg",
}

# Keywords used to identify the taxonomy/workflow document in support_docs
TAXONOMY_FILE_KEYWORDS = (
    "workflow", "triage", "playbook", "procedure",
    "support_guide", "runbook", "categories",
)
