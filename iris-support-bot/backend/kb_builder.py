"""
kb_builder.py — indexes support documents into ChromaDB.

Call build_knowledge_base() once on first run, then again whenever the team
updates documents in support_docs/. The taxonomy is re-parsed automatically
when the service restarts (or the config cell re-runs in Colab).
"""
import os
import chromadb
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import settings

# Shared ChromaDB client — imported by helpers.py for search
persistent_client = chromadb.PersistentClient(path=settings.chroma_db_path)
embeddings        = HuggingFaceEmbeddings(model_name=settings.embedding_model)

# Splitters — larger chunks for workflow docs to preserve if→then logic chains
_SPLITTER_WORKFLOW = RecursiveCharacterTextSplitter(
    chunk_size=1200, chunk_overlap=300,
    separators=["\n\n", "\n", ". ", " "],
)
_SPLITTER_DEFAULT = RecursiveCharacterTextSplitter(
    chunk_size=800, chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " "],
)


def _detect_doc_type(filename: str) -> str:
    name = filename.lower()
    if any(k in name for k in ("workflow", "playbook", "triage", "procedure",
                                "runbook", "support_guide")):
        return "workflow"
    if any(k in name for k in ("faq", "mock", "qa", "questions", "answers")):
        return "faq"
    return "standard"


def _load_file(filepath: str) -> list:
    ext = os.path.splitext(filepath)[1].lower()
    try:
        if ext == ".pdf":
            return PyPDFLoader(filepath).load()
        elif ext in (".docx", ".doc"):
            return Docx2txtLoader(filepath).load()
        elif ext == ".txt":
            return TextLoader(filepath, encoding="utf-8").load()
        else:
            print(f"   ⏭️  Skipping unsupported type: {os.path.basename(filepath)}")
            return []
    except Exception as exc:
        print(f"   ❌ Could not load {os.path.basename(filepath)}: {exc}")
        return []


def build_knowledge_base() -> bool:
    """
    (Re)indexes all documents in support_docs into ChromaDB.

    Safe to call multiple times — always wipes and rebuilds the collection.
    Returns True on success, False if no documents were found.
    """
    src = settings.source_data_dir
    if not os.path.exists(src):
        print(f"❌ [kb] source_data_dir not found: {src}")
        return False

    # Wipe existing collection
    try:
        persistent_client.delete_collection(settings.collection_name)
        print(f"🗑️  [kb] Cleared collection: {settings.collection_name}")
    except Exception:
        pass

    print(f"\n🚀 [kb] Indexing from: {src}")
    all_chunks = []
    supported  = {".txt", ".pdf", ".docx", ".doc"}

    for root, _, files in os.walk(src):
        for fname in sorted(files):
            if os.path.splitext(fname)[1].lower() not in supported:
                continue
            docs = _load_file(os.path.join(root, fname))
            if not docs:
                continue

            doc_type = _detect_doc_type(fname)
            splitter = _SPLITTER_WORKFLOW if doc_type == "workflow" else _SPLITTER_DEFAULT
            chunks   = splitter.split_documents(docs)

            for chunk in chunks:
                chunk.metadata["doc_type"]    = doc_type
                chunk.metadata["source_file"] = fname

            print(f"   📄 {fname}  [{doc_type}]  ({len(docs)} page(s) → {len(chunks)} chunks)")
            all_chunks.extend(chunks)

    if not all_chunks:
        print("❌ [kb] No documents found.")
        return False

    Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        client=persistent_client,
        collection_name=settings.collection_name,
    )
    print(f"✅ [kb] {len(all_chunks)} chunks indexed.\n")
    return True
