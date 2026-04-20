# 🌱 IRIS Carbon Support Chatbot

RAG-powered support assistant for the IRIS Carbon ESG reporting platform.  
FastAPI backend · LangGraph agents · ChromaDB · React frontend (no build step).

---

## Quick start

```bash
# 1. Clone / copy this folder
# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# 5. Add your support documents
# Copy .txt, .pdf, .docx files into support_docs/
# Make sure your workflow/triage document filename contains one of:
#   workflow, triage, playbook, procedure, support_guide, runbook, categories

# 6. Start
python run.py

# Open http://localhost:8000 in your browser
```

The first run indexes all documents automatically.  
After updating documents: `python run.py --rebuild`

---

## Project structure

```
iris-support-bot/
├── backend/
│   ├── config.py       # all settings, loaded from .env
│   ├── taxonomy.py     # parses triage categories from workflow doc (not hardcoded)
│   ├── kb_builder.py   # indexes support_docs into ChromaDB
│   ├── ticket_db.py    # SQLite ticket CRUD
│   ├── helpers.py      # retrieval, guardrails, intent classifier
│   ├── agents.py       # all LangGraph nodes
│   ├── graph.py        # compiled LangGraph app
│   └── api.py          # FastAPI endpoints + static file serving
├── frontend/
│   └── index.html      # complete React UI (no build step, CDN deps)
├── support_docs/       # put your documents here
├── chroma_db/          # auto-created on first run
├── .env.example
├── requirements.txt
├── run.py              # one-command startup
└── README.md
```

---

## Updating the knowledge base

When the team updates any document in `support_docs/`:

```bash
python run.py --rebuild
```

Or call the admin endpoint:
```bash
curl -X POST http://localhost:8000/api/rebuild-kb
```

The triage taxonomy (categories and sub-categories) is re-parsed from the
workflow document automatically on every rebuild — nothing is hardcoded.

---

## API reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/chat` | Main chat endpoint |
| GET | `/api/tickets` | List tickets (`?status=open` optional) |
| PATCH | `/api/tickets/{id}/status` | Update ticket status |
| POST | `/api/rebuild-kb` | Re-index documents (admin) |
| GET | `/api/health` | Liveness check |

### Chat request/response

```json
POST /api/chat
{ "message": "I can't log in", "session_state": {} }

→ { "response": "...", "session_state": { ... }, "debug_log": "..." }
```

The `session_state` object must be sent back on every subsequent request
for the same conversation. The server is stateless between requests.

---

## Integrating with React + .NET Core

**React**: store `session_state` in component state or `sessionStorage`.
Send it back on every request. See `frontend/index.html` for a working example.

**.NET Core**: reads tickets directly from the SQLite database (or Postgres
in production). No need to call the Python service for ticket reads.

For production: swap `TICKET_DB_PATH` for a Postgres connection string and
update the four functions in `backend/ticket_db.py` to use psycopg2.

---

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | required | Groq API key |
| `SOURCE_DATA_DIR` | `./support_docs` | Document directory |
| `CHROMA_DB_PATH` | `./chroma_db` | Vector database path |
| `TICKET_DB_PATH` | `./tickets.db` | SQLite database path |
| `HOST` | `0.0.0.0` | Server host |
| `PORT` | `8000` | Server port |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model name |
