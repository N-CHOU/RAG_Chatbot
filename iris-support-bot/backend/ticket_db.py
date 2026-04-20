"""
ticket_db.py — SQLite ticket CRUD.

For production, swap sqlite3 for psycopg2 / SQLAlchemy pointing at Postgres.
Only these four functions need changing for that migration.
"""
import sqlite3
import datetime
from backend.config import settings, IRIS_MODULES, ROUTING_RULES


def init_ticket_db() -> None:
    conn = sqlite3.connect(settings.ticket_db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            ticket_id    TEXT PRIMARY KEY,
            client_name  TEXT,
            org_name     TEXT,
            module       TEXT,
            priority     TEXT,
            status       TEXT DEFAULT 'open',
            summary      TEXT,
            assigned_to  TEXT,
            created_at   TEXT,
            category     TEXT,
            sub_category TEXT
        )
    """)
    conn.commit()
    conn.close()
    print(f"✅ [tickets] DB ready: {settings.ticket_db_path}")


def create_ticket(
    client_name: str,
    org_name:    str,
    module:      str,
    priority:    str,
    summary:     str,
    category:    str = "",
    sub_category: str = "",
) -> tuple[str, str]:
    ticket_id   = f"IRC-{datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    assigned_to = ROUTING_RULES.get(module, ROUTING_RULES["General"])
    created_at  = datetime.datetime.now().isoformat()

    conn = sqlite3.connect(settings.ticket_db_path)
    conn.execute("""
        INSERT INTO tickets
          (ticket_id, client_name, org_name, module, priority, status,
           summary, assigned_to, created_at, category, sub_category)
        VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?)
    """, (ticket_id, client_name, org_name, module, priority,
          summary, assigned_to, created_at, category, sub_category))
    conn.commit()
    conn.close()
    return ticket_id, assigned_to


def get_all_tickets(status: str = "") -> list[dict]:
    conn = sqlite3.connect(settings.ticket_db_path)
    cur  = conn.cursor()
    if status:
        cur.execute(
            "SELECT * FROM tickets WHERE status = ? ORDER BY created_at DESC", (status,)
        )
    else:
        cur.execute("SELECT * FROM tickets ORDER BY created_at DESC")
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    conn.close()
    return rows


def update_ticket_status(ticket_id: str, status: str) -> bool:
    conn = sqlite3.connect(settings.ticket_db_path)
    cur  = conn.execute(
        "UPDATE tickets SET status = ? WHERE ticket_id = ?", (status, ticket_id)
    )
    conn.commit()
    conn.close()
    return cur.rowcount > 0
