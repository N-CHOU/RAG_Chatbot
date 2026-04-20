"""
taxonomy.py — parses TRIAGE_CATEGORIES from the workflow .txt file at startup.

The team maintains one document. When they update it, call rebuild_kb() and
restart the service. No Python changes needed, no hardcoded category lists.
"""
import os
import re
from backend.config import settings, TAXONOMY_FILE_KEYWORDS


# ── Fallback taxonomy ─────────────────────────────────────────────────────────
# Used if the document can't be found or parsed. Keeps the service alive.
FALLBACK_TAXONOMY: dict[str, list[str]] = {
    "Login or Access Issue": [
        "Unable to log in",
        "Forgot password / password reset not working",
        "OTP or verification email not received",
        "SSO login issue",
        "Account locked or blocked",
        "Getting an invalid credentials error",
    ],
    "Data Upload or Entry Issue": [
        "File upload failing or stuck",
        "Data not saving after entry",
        "Import template errors",
        "Duplicate entries appearing",
        "Missing fields or columns",
    ],
    "Incorrect Data or Calculations": [
        "Emission figures look wrong",
        "KPI values not updating",
        "Scope 1/2/3 totals incorrect",
        "Currency or unit conversion issue",
        "Benchmark comparison seems off",
    ],
    "Reports or Downloads Issue": [
        "Report generation failing",
        "Downloaded file is empty or corrupted",
        "Report missing data sections",
        "Cannot export to PDF or Excel",
        "Scheduled report not arriving",
    ],
    "Something Not Working (Bug / Performance Issue)": [
        "Page not loading or crashing",
        "Feature button not responding",
        "Slow performance or timeouts",
        "Error message appearing unexpectedly",
        "Charts or graphs not displaying",
    ],
    "Help, Setup or Feature Request": [
        "Need help setting up a module",
        "How-to question about a feature",
        "Request for a new feature",
        "Training or onboarding request",
        "Integration or API question",
    ],
}


def _find_taxonomy_file() -> str | None:
    """Walk support_docs and return the path of the first matching .txt file."""
    for root, _, files in os.walk(settings.source_data_dir):
        for fname in files:
            if fname.lower().endswith(".txt"):
                if any(kw in fname.lower() for kw in TAXONOMY_FILE_KEYWORDS):
                    return os.path.join(root, fname)
    return None


def parse_triage_taxonomy() -> dict[str, list[str]]:
    """
    Parse the Step 1 / Step 2 structure from the workflow document.

    Expected format (tolerates variations in bullet chars, spacing, numbering):

        Step 1:
        List of Categories:
        * Category Name One
        * Category Name Two

        Step 2:
        List of sub-categories:
        1. Category Name One
        * Sub-category A
        * Sub-category B
        2. Category Name Two
        * Sub-category C

    Returns the fallback dict if the file is missing or unparseable.
    """
    path = _find_taxonomy_file()
    if not path:
        print("⚠️  [taxonomy] No taxonomy file found. Using fallback.")
        print(f"   Tip: name your workflow .txt to include one of: {TAXONOMY_FILE_KEYWORDS}")
        return FALLBACK_TAXONOMY.copy()

    print(f"📋 [taxonomy] Parsing from: {os.path.basename(path)}")
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read()

        taxonomy: dict[str, list[str]] = {}

        # Isolate Step 2 block
        step2_match = re.search(r"Step\s*2\s*[:\-]?", raw, re.IGNORECASE)
        step2_text  = raw[step2_match.end():] if step2_match else raw

        # Match numbered category headers inside Step 2
        cat_re    = re.compile(r"^\s*\d+[\.\)]\s*\*{0,2}(.+?)\*{0,2}\s*$", re.MULTILINE)
        bullet_re = re.compile(r"^\s*[*\-•]\s+(.+?)\s*$", re.MULTILINE)

        blocks = list(cat_re.finditer(step2_text))
        for i, m in enumerate(blocks):
            cat  = m.group(1).strip().strip("*").strip()
            s    = m.end()
            e    = blocks[i + 1].start() if i + 1 < len(blocks) else len(step2_text)
            subs = [b.group(1).strip() for b in bullet_re.finditer(step2_text[s:e])]
            if cat and subs:
                taxonomy[cat] = subs

        # Fallback: try Step 1 bullets as flat category list
        if len(taxonomy) < 2:
            step1_match = re.search(r"Step\s*1\s*[:\-]?", raw, re.IGNORECASE)
            s1_start    = step1_match.end() if step1_match else 0
            s1_end      = step2_match.start() if step2_match else len(raw)
            cats        = [b.group(1).strip() for b in bullet_re.finditer(raw[s1_start:s1_end])]
            if cats:
                taxonomy = {c: ["General issue"] for c in cats}

        if len(taxonomy) < 2:
            raise ValueError(f"Only {len(taxonomy)} categories extracted — likely malformed file.")

        print(f"   ✅ {len(taxonomy)} categories:")
        for cat, subs in taxonomy.items():
            print(f"      • {cat} ({len(subs)} sub-categories)")

        return taxonomy

    except Exception as exc:
        print(f"   ❌ Parse error: {exc} — using fallback taxonomy.")
        return FALLBACK_TAXONOMY.copy()


# Loaded once at import time. Refreshed by calling rebuild_kb() which restarts
# the service (or hot-reloads in uvicorn --reload dev mode).
TRIAGE_CATEGORIES: dict[str, list[str]] = parse_triage_taxonomy()
CATEGORY_LIST: list[str] = list(TRIAGE_CATEGORIES.keys())
