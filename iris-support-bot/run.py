"""
run.py — start the IRIS Carbon Support chatbot.

Usage:
    python run.py              # start server (builds KB if needed)
    python run.py --rebuild    # force re-index documents before starting
"""
import sys
import os
import uvicorn

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from backend.config import settings
from backend.ticket_db import init_ticket_db
from backend.kb_builder import build_knowledge_base, persistent_client

def kb_has_data() -> bool:
    try:
        col = persistent_client.get_collection(settings.collection_name)
        return col.count() > 0
    except Exception:
        return False


if __name__ == "__main__":
    force_rebuild = "--rebuild" in sys.argv

    init_ticket_db()

    if force_rebuild or not kb_has_data():
        print("📚 Building knowledge base…")
        ok = build_knowledge_base()
        if not ok:
            print(
                "\n⚠️  No documents found in support_docs/.\n"
                "    Add your .txt, .pdf, or .docx files there and re-run.\n"
                "    The chatbot will start but won't be able to answer questions.\n"
            )
    else:
        print("✅ Knowledge base already built — use --rebuild to re-index.")

    print(f"\n🌱 Starting IRIS Carbon Support on http://{settings.host}:{settings.port}")
    print("   Open that URL in your browser to use the chatbot.\n")

    uvicorn.run(
        "backend.api:api",
        host=settings.host,
        port=settings.port,
        reload=False,
    )
