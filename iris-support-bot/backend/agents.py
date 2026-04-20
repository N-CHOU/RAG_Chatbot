"""
agents.py — all LangGraph nodes.

Architecture (v8):
- support_node handles answering AND the escalation flow in one place
- No rigid JSON-per-turn state machine for answering
- Escalation choice: keyword matching (reliable) not an LLM call
- Category/subcategory: number-first matching then fuzzy text fallback
- "I don't know" detection: phrase scan on response text, not a judge LLM
- JSON used only for ticket extraction (structured data) and identity parsing
"""
import json
import re
from typing import TypedDict, List

from langchain_core.messages import SystemMessage, HumanMessage

from backend.config import IRIS_MODULES, ROUTING_RULES
from backend.helpers import llm, llm_structured, sanitise, SAFETY_CONSTRAINT
from backend.helpers import search_kb_hyde, build_context
from backend.ticket_db import create_ticket
from backend.taxonomy import TRIAGE_CATEGORIES, CATEGORY_LIST


# ── State ─────────────────────────────────────────────────────────────────────
class AgentState(TypedDict, total=False):
    query:              str
    response:           str
    next_node:          str
    debug_log:          str
    session_messages:   List[dict]   # [{"role": "user"|"bot", "text": str}]
    client_name:        str
    org_name:           str
    triage_step:        str          # see state machine below
    ticket_category:    str
    ticket_subcategory: str
    ticket_type:        str          # "support" | "call_request"
    original_query:     str


# ── Helpers ───────────────────────────────────────────────────────────────────
def _append(state: dict, role: str, text: str) -> list:
    msgs = list(state.get("session_messages") or [])
    msgs.append({"role": role, "text": text})
    return msgs


def _history(state: dict, n: int = 6) -> str:
    msgs = state.get("session_messages") or []
    return "\n".join(
        f"{'User' if m['role'] == 'user' else 'Bot'}: {m['text']}"
        for m in msgs[-n:]
    )


# ── System prompt ─────────────────────────────────────────────────────────────
_SYSTEM = """You are the IRIS Carbon support assistant — helpful, concise, and professional.

IRIS Carbon is an ESG reporting SaaS platform. You help users with:
- Platform issues: login, data upload, calculations, reports, bugs
- ESG questions: GHG Protocol, Scope 1/2/3, CSRD, GRI, TCFD, ISSB

RULES:
1. Answer using the provided Context. If context is partial, give what you can and say so clearly.
2. Be specific and step-by-step for technical issues.
3. Stay on IRIS Carbon and ESG topics. Politely decline unrelated requests.
4. Never ask for passwords, tokens, API keys, MFA codes, or credentials.
   Direct users to use the platform's own password-reset or account-recovery flow.
5. Do NOT offer to raise a ticket at the end of every message — only when you genuinely cannot help.
6. Keep responses focused. No unnecessary filler."""

# Phrases that indicate the LLM explicitly admitted it has no information.
# Used to decide whether to offer escalation. Much more reliable than a judge LLM.
_NO_ANSWER_PHRASES = (
    "i don't have", "i do not have", "i'm not able to find",
    "i cannot find", "not available in", "no information",
    "outside of what i know", "i'm unable to", "cannot answer",
    "don't have enough", "not in my knowledge", "no details available",
    "i have no", "i lack", "beyond my knowledge",
)


# ── ROUTER ────────────────────────────────────────────────────────────────────
def router_node(state: dict) -> dict:
    from backend.helpers import classify_intent  # avoid circular at module level

    triage_step = state.get("triage_step", "none")

    # Reset stale state after a completed issue
    if triage_step == "done":
        triage_step = "none"
        state = {**state, "triage_step": "none", "ticket_category": "",
                 "ticket_subcategory": "", "ticket_type": "", "original_query": ""}

    # Mid-flow: skip re-classification
    if triage_step in ("awaiting_identity", "offered_escalation",
                       "awaiting_ticket_category", "awaiting_ticket_subcategory"):
        return {
            "next_node":          "support",
            "triage_step":        triage_step,
            "ticket_category":    state.get("ticket_category",    ""),
            "ticket_subcategory": state.get("ticket_subcategory", ""),
            "ticket_type":        state.get("ticket_type",        "support"),
            "original_query":     state.get("original_query",     ""),
            "debug_log":          state.get("debug_log", "") + f"\n🚦 passthrough ({triage_step})",
        }

    route, category = classify_intent(state["query"])
    return {
        "next_node":          route,
        "triage_step":        "none",
        "ticket_category":    category,
        "ticket_subcategory": "",
        "ticket_type":        "support",
        "original_query":     "",
        "debug_log":          state.get("debug_log", "") + f"\n🚦 {route}" + (f" | {category}" if category else ""),
    }


# ── SUPPORT NODE ──────────────────────────────────────────────────────────────
def support_node(state: dict) -> dict:
    """
    Handles: identity collection, escalation flow, and main answering.

    State machine:
      none                    → answer query, or offer escalation
      awaiting_identity       → parse name/org, welcome user
      offered_escalation      → keyword-match choice (ticket / call / retry)
      awaiting_ticket_category    → collect category for ticket
      awaiting_ticket_subcategory → collect subcategory → hand to ticket_node
    """
    query       = state["query"]
    triage_step = state.get("triage_step", "none")
    debug       = state.get("debug_log", "")
    msgs        = _append(state, "user", query)

    # ── Identity collection ────────────────────────────────────────────────────
    if triage_step == "awaiting_identity":
        extract_prompt = (
            f'Extract the first name and company/organisation from this message: "{query}"\n'
            "Return ONLY JSON with keys 'name' and 'org'. Use empty string if not found.\n"
            'Example: {"name": "Sarah", "org": "Acme Corp"}'
        )
        try:
            raw  = llm_structured.invoke([HumanMessage(content=extract_prompt)]).content
            m    = re.search(r"\{.*?\}", raw, re.DOTALL)
            data = json.loads(m.group() if m else raw)
            client_name = data.get("name", "").strip() or ""
            org_name    = data.get("org",  "").strip() or ""
        except Exception:
            client_name, org_name = "", ""

        greeting = f"Thanks{', ' + client_name if client_name else ''}! " if client_name else "Thanks! "
        response = (
            greeting + "How can I help you today?\n\n"
            "Describe your issue, ask anything about the IRIS Carbon platform, "
            "or ask an ESG question — I'll do my best to help."
        )
        msgs = _append({"session_messages": msgs}, "bot", response)
        return {
            "response":         sanitise(response),
            "triage_step":      "none",
            "client_name":      client_name or state.get("client_name", ""),
            "org_name":         org_name    or state.get("org_name", ""),
            "session_messages": msgs,
            "debug_log":        debug + f"\n👤 {client_name} / {org_name}",
        }

    # ── Escalation choice (keyword matching — no LLM call) ────────────────────
    if triage_step == "offered_escalation":
        q = query.lower().strip()
        if any(k in q for k in ("ticket", "email", "1", "one", "log", "raise", "submit", "open")):
            choice = "ticket"
        elif any(k in q for k in ("call", "phone", "ring", "2", "two", "speak", "talk", "back", "callback")):
            choice = "call"
        else:
            choice = "retry"   # user provided more info or rephrased

        if choice == "retry":
            response = (
                "No problem — please describe your issue in more detail "
                "(include any error messages you see) and I'll search again."
            )
            msgs = _append({"session_messages": msgs}, "bot", response)
            return {
                "response":         sanitise(response),
                "triage_step":      "none",
                "session_messages": msgs,
                "debug_log":        debug + "\n🔁 retry",
            }

        ticket_type = "call_request" if choice == "call" else "support"
        action      = "call back" if ticket_type == "call_request" else "support ticket"
        numbered    = "\n".join(f"{i+1}. {c}" for i, c in enumerate(CATEGORY_LIST))
        response    = (
            f"Got it — I'll log a {action}.\n\n"
            "What type of issue is this? (Helps route it to the right team.)\n\n"
            f"{numbered}\n\n_(Reply with a number or describe it.)_"
        )
        msgs = _append({"session_messages": msgs}, "bot", response)
        return {
            "response":         sanitise(response),
            "triage_step":      "awaiting_ticket_category",
            "ticket_type":      ticket_type,
            "session_messages": msgs,
            "debug_log":        debug + f"\n🎫 choice={choice}",
        }

    # ── Ticket category collection ─────────────────────────────────────────────
    if triage_step == "awaiting_ticket_category":
        matched = None
        q       = query.strip()
        if q.isdigit():
            idx = int(q) - 1
            if 0 <= idx < len(CATEGORY_LIST):
                matched = CATEGORY_LIST[idx]
        if not matched:
            matched = next(
                (c for c in CATEGORY_LIST
                 if c.lower() in query.lower() or any(
                     w in query.lower() for w in c.lower().split() if len(w) > 3)),
                state.get("ticket_category") or CATEGORY_LIST[0]
            )
        sub_list = TRIAGE_CATEGORIES[matched]
        numbered  = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sub_list))
        response  = (
            f"**{matched}** — which of these best describes it?\n\n"
            f"{numbered}\n\n_(Reply with a number or describe it.)_"
        )
        msgs = _append({"session_messages": msgs}, "bot", response)
        return {
            "response":           sanitise(response),
            "triage_step":        "awaiting_ticket_subcategory",
            "ticket_category":    matched,
            "session_messages":   msgs,
            "debug_log":          debug + f"\n🗂️  cat={matched}",
        }

    # ── Ticket subcategory collection → hand off to ticket_node ───────────────
    if triage_step == "awaiting_ticket_subcategory":
        category = state.get("ticket_category", "")
        sub_list = TRIAGE_CATEGORIES.get(category, [])
        matched  = None
        q        = query.strip()
        if q.isdigit():
            idx = int(q) - 1
            if 0 <= idx < len(sub_list):
                matched = sub_list[idx]
        if not matched:
            matched = next(
                (s for s in sub_list
                 if s.lower() in query.lower() or any(
                     w in query.lower() for w in s.lower().split() if len(w) > 3)),
                sub_list[0] if sub_list else query[:60]
            )
        msgs = _append({"session_messages": msgs}, "bot", "Creating your ticket…")
        return {
            "next_node":          "ticket",
            "triage_step":        "done",
            "ticket_subcategory": matched,
            "session_messages":   msgs,
            "debug_log":          debug + f"\n🗂️  sub={matched} → ticket",
        }

    # ── Main answering flow ────────────────────────────────────────────────────
    original_query = query
    category_hint  = state.get("ticket_category", "")
    chunks         = search_kb_hyde(query, category=category_hint)
    context        = build_context(chunks)
    history        = _history({"session_messages": msgs})

    user_msg = (
        (f"Recent conversation:\n{history}\n\n" if history else "")
        + (f"Context from knowledge base:\n{context}\n\n" if context else "")
        + f"User question: {query}"
    )

    resp       = llm.invoke([SystemMessage(content=_SYSTEM), HumanMessage(content=user_msg)])
    bot_answer = sanitise(resp.content.strip())

    # Detect genuine "I don't know" by phrase scan — reliable, no second LLM call
    is_unknown = any(p in bot_answer.lower() for p in _NO_ANSWER_PHRASES)

    msgs = _append({"session_messages": msgs}, "bot", bot_answer)

    if not is_unknown:
        return {
            "response":         bot_answer,
            "triage_step":      "none",
            "original_query":   original_query,
            "session_messages": msgs,
            "debug_log":        debug + f" | answered | chunks={len(chunks)}",
        }
    else:
        escalation = (
            "\n\n---\n"
            "I wasn't able to find a complete answer for this. What would you like to do?\n\n"
            "1. **Raise a support ticket** — the team will investigate and reply by email\n"
            "2. **Request a call back** — someone will phone you\n"
            "3. **Try again** — add more detail or rephrase your question\n\n"
            "_(Reply with 1, 2, 3, or describe what you'd like.)_"
        )
        msgs = _append({"session_messages": msgs}, "bot", escalation)
        return {
            "response":         sanitise(bot_answer + escalation),
            "triage_step":      "offered_escalation",
            "original_query":   original_query,
            "session_messages": msgs,
            "debug_log":        debug + f" | unknown → escalation | chunks={len(chunks)}",
        }


# ── ESG NODE ──────────────────────────────────────────────────────────────────
def esg_node(state: dict) -> dict:
    query   = state["query"]
    chunks  = search_kb_hyde(query, k=5)
    context = build_context(chunks)
    history = _history(state)

    user_msg = (
        (f"Recent conversation:\n{history}\n\n" if history else "")
        + (f"Relevant context:\n{context}\n\n" if context else "")
        + f"Question: {query}"
    )
    esg_system = (
        "You are an ESG expert supporting IRIS Carbon clients. "
        "Answer accurately, citing GHG Protocol, GRI, TCFD, ISSB, CSRD where relevant. "
        "Be practical. Use context passages if helpful, your training knowledge otherwise. "
        "Do not hedge unnecessarily." + SAFETY_CONSTRAINT
    )
    resp     = llm.invoke([SystemMessage(content=esg_system), HumanMessage(content=user_msg)])
    response = sanitise(resp.content.strip())
    new_msgs = _append(state, "user", query)
    new_msgs = _append({"session_messages": new_msgs}, "bot", response)
    return {
        "response":         response,
        "triage_step":      "none",
        "session_messages": new_msgs,
        "debug_log":        state.get("debug_log", "") + f"\n✅ ESG | chunks={len(chunks)}",
    }


# ── TICKET NODE ───────────────────────────────────────────────────────────────
def ticket_node(state: dict) -> dict:
    category    = state.get("ticket_category",    "General")
    sub_cat     = state.get("ticket_subcategory", "")
    ticket_type = state.get("ticket_type",        "support")
    original    = state.get("original_query",     state.get("query", ""))

    if ticket_type == "call_request":
        category = "Phone Call Request"
        sub_cat  = sub_cat or "General enquiry"

    conv = _history(state, n=12) or original

    extraction_prompt = (
        "Extract support ticket fields from this conversation. "
        "Return ONLY JSON with keys: module, priority, summary.\n"
        f"Ticket type: {'CALL BACK REQUEST' if ticket_type == 'call_request' else 'SUPPORT TICKET'}\n"
        f"Category: {category}" + (f" > {sub_cat}" if sub_cat else "") + "\n"
        f"Modules: {', '.join(IRIS_MODULES)}\n"
        "Priority: critical | high | standard | low\n"
        "Summary: 1-2 sentences — what client can't do, what they tried, any errors seen.\n\n"
        f"Conversation:\n{conv}"
    )
    try:
        raw    = llm_structured.invoke([HumanMessage(content=extraction_prompt)]).content
        m      = re.search(r"\{.*?\}", raw, re.DOTALL)
        td     = json.loads(m.group() if m else raw)
        module   = td.get("module",   "General")
        priority = td.get("priority", "standard")
        summary  = td.get("summary",  original[:200])
        if module not in IRIS_MODULES:
            module = "General"
    except Exception as exc:
        print(f"   ⚠️  ticket extraction fallback: {exc}")
        module, priority, summary = "General", "standard", original[:200]

    client_name = state.get("client_name", "") or "Demo User"
    org_name    = state.get("org_name",    "") or "Demo Organisation"

    tid, assigned_to = create_ticket(
        client_name=client_name, org_name=org_name,
        module=module, priority=priority, summary=summary,
        category=category, sub_category=sub_cat,
    )

    action = (
        "📞 **Call Back Request** — someone from the team will contact you shortly."
        if ticket_type == "call_request"
        else "📋 **Support Ticket** — the team will reply by email."
    )
    response = (
        f"{action}\n\n"
        f"**Ticket #{tid}**\n"
        f"- **Client:** {client_name} ({org_name})\n"
        f"- **Issue:** {category}" + (f" › {sub_cat}" if sub_cat else "") + "\n"
        f"- **Module:** {module} | **Priority:** {priority.capitalize()}\n"
        f"- **Assigned to:** {assigned_to}\n"
        f"- **Summary:** {summary}\n\n"
        "Expected response: within 2 business hours for High/Critical issues."
    )
    new_msgs = _append(state, "bot", sanitise(response))
    return {
        "response":         sanitise(response),
        "triage_step":      "done",
        "session_messages": new_msgs,
        "debug_log":        state.get("debug_log", "") + f"\n🎫 {tid} → {assigned_to}",
    }


# ── GENERAL NODE ──────────────────────────────────────────────────────────────
def general_node(state: dict) -> dict:
    query    = state["query"]
    is_first = len(state.get("session_messages") or []) == 0
    client   = state.get("client_name", "")

    # First contact: ask for name + org before anything else
    if is_first and not client:
        response = (
            "Hi! Welcome to IRIS Carbon Support. 👋\n\n"
            "Before we start, could I get your **name** and **company**? "
            "This helps us personalise any tickets we raise.\n\n"
            "_(e.g. 'Sarah Chen, Acme Corp')_"
        )
        new_msgs = _append(state, "user", query)
        new_msgs = _append({"session_messages": new_msgs}, "bot", response)
        return {
            "response":         sanitise(response),
            "triage_step":      "awaiting_identity",
            "session_messages": new_msgs,
            "debug_log":        state.get("debug_log", "") + "\n💬 identity prompt",
        }

    prompt = (
        "You are the IRIS Carbon support chatbot. The user sent a greeting or off-topic message. "
        "Respond warmly in 1-2 sentences and invite them to describe their issue or ask a question."
        + SAFETY_CONSTRAINT
    )
    resp     = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=query)])
    response = sanitise(resp.content.strip())
    new_msgs = _append(state, "user", query)
    new_msgs = _append({"session_messages": new_msgs}, "bot", response)
    return {
        "response":         response,
        "triage_step":      "none",
        "session_messages": new_msgs,
        "debug_log":        state.get("debug_log", "") + "\n💬 general",
    }
