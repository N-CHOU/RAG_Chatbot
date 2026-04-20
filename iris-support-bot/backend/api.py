"""
api.py — FastAPI REST layer.

Endpoints:
  POST /api/chat           — main chat endpoint (stateless, session state owned by client)
  GET  /api/tickets        — list tickets (optional ?status=open)
  POST /api/rebuild-kb     — re-index documents and re-parse taxonomy
  GET  /api/health         — liveness check

The React frontend talks to /api/*. The static frontend files are served
from /frontend by FastAPI's StaticFiles.
"""
import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.config import settings
from backend.graph import app as langgraph_app
from backend.ticket_db import get_all_tickets, update_ticket_status, init_ticket_db
from backend.kb_builder import build_knowledge_base
from backend.taxonomy import parse_triage_taxonomy, TRIAGE_CATEGORIES, CATEGORY_LIST


# ── App setup ─────────────────────────────────────────────────────────────────
api = FastAPI(title="IRIS Carbon Support API", version="1.0.0")

api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Tighten to your React origin in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Shared invocation core ─────────────────────────────────────────────────────
def _invoke(message: str, sess: dict) -> tuple[str, dict, str]:
    """
    Core function shared by the API and any test harness.
    Returns (response_text, updated_session_state, debug_log).
    """
    invoke_state = {
        "query":              message,
        "client_name":        sess.get("client_name",        ""),
        "org_name":           sess.get("org_name",           ""),
        "debug_log":          "",
        "triage_step":        sess.get("triage_step",        "none"),
        "ticket_category":    sess.get("ticket_category",    ""),
        "ticket_subcategory": sess.get("ticket_subcategory", ""),
        "ticket_type":        sess.get("ticket_type",        "support"),
        "original_query":     sess.get("original_query",     ""),
        "session_messages":   sess.get("session_messages",   []),
    }
    result   = langgraph_app.invoke(invoke_state)
    new_sess = dict(sess)
    for key in ("triage_step", "ticket_category", "ticket_subcategory",
                "ticket_type", "original_query", "session_messages",
                "client_name", "org_name"):
        if key in result:
            new_sess[key] = result[key]
    return result.get("response", ""), new_sess, result.get("debug_log", "")


# ── Request / Response models ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message:       str
    session_state: dict[str, Any] = {}


class ChatResponse(BaseModel):
    response:      str
    session_state: dict[str, Any]
    debug_log:     str = ""


class TicketStatusUpdate(BaseModel):
    status: str


# ── Chat endpoint ─────────────────────────────────────────────────────────────
@api.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Main chat endpoint — stateless.

    The client (React) sends the full session_state blob and gets back
    an updated one. The server holds no per-user state between requests.

    React usage:
        const [sess, setSess] = useState({});
        const r = await fetch('/api/chat', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ message: text, session_state: sess }),
        });
        const d = await r.json();
        setSess(d.session_state);
        appendMessage('bot', d.response);
    """
    try:
        response, new_sess, log = _invoke(req.message, req.session_state)
        return ChatResponse(response=response, session_state=new_sess, debug_log=log)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Ticket endpoints ──────────────────────────────────────────────────────────
@api.get("/api/tickets")
async def list_tickets(status: str = ""):
    """Return tickets. Optional ?status=open filter."""
    return get_all_tickets(status=status)


@api.patch("/api/tickets/{ticket_id}/status")
async def patch_ticket_status(ticket_id: str, body: TicketStatusUpdate):
    """Update a ticket's status (e.g. open → resolved)."""
    ok = update_ticket_status(ticket_id, body.status)
    if not ok:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return {"ok": True}


# ── Admin endpoints ───────────────────────────────────────────────────────────
@api.post("/api/rebuild-kb")
async def rebuild_kb():
    """
    Re-index all documents and re-parse the taxonomy.
    Call after updating any file in support_docs/.
    Protect with API key auth before exposing publicly.
    """
    import importlib
    import backend.taxonomy as tax_module

    # Re-parse taxonomy in-place
    new_taxonomy = parse_triage_taxonomy()
    tax_module.TRIAGE_CATEGORIES.clear()
    tax_module.TRIAGE_CATEGORIES.update(new_taxonomy)
    tax_module.CATEGORY_LIST.clear()
    tax_module.CATEGORY_LIST.extend(new_taxonomy.keys())

    ok = build_knowledge_base()
    return {"status": "ok" if ok else "error", "categories": len(new_taxonomy)}


@api.get("/api/health")
async def health():
    return {
        "status":     "ok",
        "model":      settings.llm_model,
        "categories": len(TRIAGE_CATEGORIES),
    }


# ── Serve frontend ────────────────────────────────────────────────────────────
_FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

if os.path.isdir(_FRONTEND_DIR):
    api.mount("/assets", StaticFiles(directory=os.path.join(_FRONTEND_DIR, "assets"),
              html=False), name="assets") if os.path.isdir(
              os.path.join(_FRONTEND_DIR, "assets")) else None

    @api.get("/")
    async def serve_index():
        return FileResponse(os.path.join(_FRONTEND_DIR, "index.html"))

    @api.get("/{path:path}")
    async def serve_spa(path: str):
        """Catch-all so React Router works on page refresh."""
        file_path = os.path.join(_FRONTEND_DIR, path)
        if os.path.isfile(file_path):
            return FileResponse(file_path)
        return FileResponse(os.path.join(_FRONTEND_DIR, "index.html"))


# ── Startup ───────────────────────────────────────────────────────────────────
@api.on_event("startup")
async def startup():
    init_ticket_db()
    print("✅ IRIS Carbon Support API ready.")
