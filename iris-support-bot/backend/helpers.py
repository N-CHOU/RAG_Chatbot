"""
helpers.py — retrieval, safety guardrails, intent classifier.

Key design decisions vs earlier versions:
- No similarity threshold gate: all top-k chunks go to the LLM, which judges relevance
- HyDE + direct search merged: bridges vocabulary gap between user queries and workflow doc language
- Intent classification uses Groq with JSON prompt — the one structured call we need
- classify_intent falls back to ("support", "") on any error so the service never crashes
"""
import json
import re

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

from backend.config import settings, TAXONOMY_FILE_KEYWORDS
from backend.kb_builder import persistent_client, embeddings
from backend.taxonomy import CATEGORY_LIST

# ── LLM instances ─────────────────────────────────────────────────────────────
# One standard LLM for natural-language responses.
# One for structured extraction — explicit JSON instructions in the prompt.
llm = ChatGroq(
    model=settings.llm_model,
    temperature=settings.llm_temperature,
    groq_api_key=settings.groq_api_key,
)

# For structured JSON extraction (ticket fields, identity, intent routing)
# Groq doesn't have a native JSON mode, so we use tight prompt instructions
# and robust parsing with fallbacks.
llm_structured = ChatGroq(
    model=settings.llm_model,
    temperature=0,
    groq_api_key=settings.groq_api_key,
)

# ── Credential guardrail ──────────────────────────────────────────────────────
_CRED_PATTERNS = [
    r"\bpassword\b", r"\bpasscode\b", r"\bpin\b",
    r"\bapi[_\s-]?key\b", r"\baccess[_\s-]?token\b", r"\brefresh[_\s-]?token\b",
    r"\bcredential\b", r"\bsecret\b", r"\bmfa[_\s-]?code\b",
    r"\bauthentication[_\s-]?code\b", r"\benter.*password\b", r"\btype.*password\b",
]
_CRED_RE = re.compile("|".join(_CRED_PATTERNS), re.IGNORECASE)

SAFE_CREDENTIAL_RESPONSE = (
    "I can help with this, but please **do not share your password, tokens, or any credentials** "
    "— not with this chatbot or anyone else.\n\n"
    "For account access issues the support team will verify you through your registered email. "
    "Would you like me to raise a support ticket?"
)

SAFETY_CONSTRAINT = (
    "\n\nSECURITY RULE: Never ask for passwords, PINs, tokens, API keys, MFA codes, "
    "or any credentials. Direct users to use the platform's own password-reset flow."
)


def sanitise(text: str) -> str:
    """Block any response that requests credentials. Hard, unconditional guardrail."""
    if _CRED_RE.search(text):
        print("   🛡️  Credential guardrail triggered.")
        return SAFE_CREDENTIAL_RESPONSE
    return text


# ── KB search ─────────────────────────────────────────────────────────────────
def search_kb(query: str, k: int = 5) -> list:
    """Return top-k (doc, score) pairs. No threshold gate — LLM judges relevance."""
    try:
        db      = Chroma(client=persistent_client,
                         collection_name=settings.collection_name,
                         embedding_function=embeddings)
        results = db.similarity_search_with_score(query, k=k)
        scores  = [f"{sc:.3f}" for _, sc in results]
        print(f"   🔍 KB scores: {scores}")
        return results
    except Exception as exc:
        print(f"   ⚠️  search_kb error: {exc}")
        return []


def search_kb_hyde(user_query: str, category: str = "", k: int = 5) -> list:
    """
    HyDE (Hypothetical Document Embeddings) + direct search, merged.

    Why HyDE: the workflow doc uses agent-facing language ("Ask the user to…",
    "If they say X, do Y"). A raw user query like "I can't log in" has low
    cosine similarity to that language. Generating a hypothetical agent note
    bridges the vocabulary gap and surfaces the right chunks.

    Results from both searches are merged, deduplicated, and sorted by score.
    """
    hint = f" for a '{category}' issue" if category else ""
    hyde_prompt = (
        f"Write a 2-3 sentence internal support agent note{hint} describing "
        f"how to diagnose and resolve this issue. Use procedural language. "
        f"Do not request credentials.\nIssue: {user_query}"
    )
    try:
        hyp = llm.invoke([HumanMessage(content=hyde_prompt)]).content.strip()
    except Exception:
        hyp = user_query

    seen, merged = set(), []
    for doc, sc in search_kb(hyp, k=k) + search_kb(user_query, k=k):
        key = doc.page_content[:120]
        if key not in seen:
            seen.add(key)
            merged.append((doc, sc))

    merged.sort(key=lambda x: x[1])
    print(f"   🔍 HyDE merged: {len(merged)} unique chunks")
    return merged[:k]


def build_context(chunks: list) -> str:
    """Format chunks for the LLM context window. Workflow chunks ranked first."""
    sorted_chunks = sorted(
        chunks,
        key=lambda x: (0 if x[0].metadata.get("doc_type") == "workflow" else 1, x[1])
    )
    return "\n\n---\n\n".join(
        f"[{d.metadata.get('doc_type','?')} | {d.metadata.get('source_file','?')}]\n{d.page_content}"
        for d, _ in sorted_chunks
    )


# ── Intent classifier ─────────────────────────────────────────────────────────
def classify_intent(query: str) -> tuple[str, str]:
    """
    Returns (route, category_hint).
    route: "support" | "esg" | "ticket" | "general"

    Uses tight JSON prompt with explicit fallback parsing.
    Falls back to ("support", "") on any error — never crashes.
    """
    cat_list = "\n".join(f"- {c}" for c in CATEGORY_LIST)
    prompt = (
        "You are a routing classifier for IRIS Carbon support.\n\n"
        "Reply with ONLY a JSON object, no other text:\n"
        '{"route": "<value>", "category": "<value>"}\n\n'
        'route must be exactly one of: "support", "esg", "ticket", "general"\n'
        '  support — platform issue, how-to question, or technical problem\n'
        '  esg     — ESG concept question (Scope 3, CSRD, GRI, TCFD, ISSB)\n'
        '  ticket  — user explicitly asks to raise a ticket with no question\n'
        '  general — greeting, thanks, off-topic\n\n'
        'category must be an exact string from this list, or "" if not support:\n'
        f"{cat_list}\n\n"
        "Examples:\n"
        '{"route": "support", "category": "Login or Access Issue"}\n'
        '{"route": "esg", "category": ""}\n'
        '{"route": "general", "category": ""}'
    )
    try:
        resp = llm_structured.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=query),
        ])
        # Strip markdown fences if present
        raw  = re.sub(r"^```[\w]*\n?", "", resp.content.strip()).rstrip("`").strip()
        # Extract first JSON object even if there's surrounding text
        m    = re.search(r"\{.*?\}", raw, re.DOTALL)
        data = json.loads(m.group() if m else raw)

        route    = data.get("route", "support")
        category = data.get("category", "")

        if route not in ("support", "esg", "ticket", "general"):
            route = "support"
        if category and category not in CATEGORY_LIST:
            category = next((c for c in CATEGORY_LIST if category.lower() in c.lower()), "")

        return route, category

    except Exception as exc:
        print(f"   ⚠️  classify_intent error: {exc} — defaulting to support")
        return "support", ""
