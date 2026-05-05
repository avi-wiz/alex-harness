"""Real Gmail API tools for Alex.

Reads token.json from the repo root. On expiry the token is refreshed
automatically using the stored refresh_token + credentials.json.

Staged drafts live in process memory (STAGED_DRAFTS) until the user
confirms — same pattern as the stub email_tools.py they replace.
"""

from __future__ import annotations

import base64
import email as email_lib
import json
import os
import time
import uuid
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional

from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOKEN_PATH = _REPO_ROOT / "token.json"
_CREDS_PATH = _REPO_ROOT / "credentials.json"

SCOPES = [
    "https://mail.google.com/",
    "https://www.googleapis.com/auth/calendar",
]

# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def _get_credentials() -> Credentials:
    if not _TOKEN_PATH.exists():
        raise FileNotFoundError(
            f"token.json not found at {_TOKEN_PATH}. "
            "Run the OAuth flow first (see README)."
        )
    creds_data = json.loads(_TOKEN_PATH.read_text())
    creds = Credentials(
        token=creds_data.get("token"),
        refresh_token=creds_data.get("refresh_token"),
        token_uri=creds_data.get("token_uri", "https://oauth2.googleapis.com/token"),
        client_id=creds_data.get("client_id"),
        client_secret=creds_data.get("client_secret"),
        scopes=creds_data.get("scopes", SCOPES),
    )
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        # Persist refreshed token.
        updated = {
            "token": creds.token,
            "refresh_token": creds.refresh_token,
            "token_uri": creds.token_uri,
            "client_id": creds.client_id,
            "client_secret": creds.client_secret,
            "scopes": list(creds.scopes or SCOPES),
        }
        _TOKEN_PATH.write_text(json.dumps(updated, indent=2))
    return creds


def _gmail():
    return build("gmail", "v1", credentials=_get_credentials(), cache_discovery=False)


# ---------------------------------------------------------------------------
# Process-local staging store (same pattern as stub email_tools.py)
# ---------------------------------------------------------------------------

STAGED_DRAFTS: Dict[str, Dict[str, Any]] = {}
COMMITTED_DRAFTS: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_body(payload: Dict[str, Any]) -> str:
    """Recursively extract plain-text body from a Gmail message payload."""
    mime_type = payload.get("mimeType", "")
    if mime_type == "text/plain":
        data = payload.get("body", {}).get("data", "")
        return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="replace")
    for part in payload.get("parts", []):
        text = _decode_body(part)
        if text:
            return text
    return ""


def _header(headers: List[Dict[str, str]], name: str) -> str:
    for h in headers:
        if h["name"].lower() == name.lower():
            return h["value"]
    return ""


def _urgency(msg: Dict[str, Any]) -> str:
    labels = msg.get("labelIds", [])
    subject = _header(msg.get("payload", {}).get("headers", []), "Subject").lower()
    if "IMPORTANT" in labels or any(k in subject for k in ["urgent", "asap", "action required", "overdue"]):
        return "high"
    if "CATEGORY_PROMOTIONS" in labels or "CATEGORY_UPDATES" in labels:
        return "low"
    return "medium"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_unread(max_results: int = 10, sender_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return up to max_results unread inbox messages."""
    svc = _gmail()
    query = "is:unread in:inbox"
    if sender_filter:
        query += f" from:{sender_filter}"
    resp = svc.users().messages().list(
        userId="me", q=query, maxResults=max_results
    ).execute()
    ids = [m["id"] for m in resp.get("messages", [])]

    emails: List[Dict[str, Any]] = []
    for mid in ids:
        msg = svc.users().messages().get(
            userId="me", id=mid, format="metadata",
            metadataHeaders=["From", "Subject", "Date"]
        ).execute()
        headers = msg.get("payload", {}).get("headers", [])
        snippet = msg.get("snippet", "")
        from_raw = _header(headers, "From")
        # Parse "Name <email>" or just "email"
        if "<" in from_raw:
            from_name = from_raw.split("<")[0].strip().strip('"')
            from_email = from_raw.split("<")[1].rstrip(">").strip()
        else:
            from_name = from_raw
            from_email = from_raw
        emails.append({
            "id": mid,
            "thread_id": msg.get("threadId", ""),
            "from": from_email,
            "from_name": from_name,
            "subject": _header(headers, "Subject"),
            "snippet": snippet,
            "received_at": _header(headers, "Date"),
            "is_unread": True,
            "labels": msg.get("labelIds", []),
            "urgency": _urgency(msg),
        })
    return emails


def search_emails(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Search Gmail by free-text query (from name, subject, keywords).

    Uses Gmail's native search syntax. We pass the query through directly so
    operators like `from:`, `subject:`, `newer_than:` work, while plain words
    fall through to full-text match. Metadata-only fetch keeps this cheap.
    """
    if not query or not query.strip():
        return []
    svc = _gmail()
    resp = svc.users().messages().list(
        userId="me", q=query.strip(), maxResults=max_results
    ).execute()
    ids = [m["id"] for m in resp.get("messages", [])]

    emails: List[Dict[str, Any]] = []
    for mid in ids:
        msg = svc.users().messages().get(
            userId="me", id=mid, format="metadata",
            metadataHeaders=["From", "Subject", "Date", "Message-ID"]
        ).execute()
        headers = msg.get("payload", {}).get("headers", [])
        from_raw = _header(headers, "From")
        if "<" in from_raw:
            from_name = from_raw.split("<")[0].strip().strip('"')
            from_email = from_raw.split("<")[1].rstrip(">").strip()
        else:
            from_name = from_raw
            from_email = from_raw
        emails.append({
            "id": mid,
            "thread_id": msg.get("threadId", ""),
            "from": from_email,
            "from_name": from_name,
            "subject": _header(headers, "Subject"),
            "snippet": msg.get("snippet", ""),
            "received_at": _header(headers, "Date"),
            "rfc822_message_id": _header(headers, "Message-ID"),
            "labels": msg.get("labelIds", []),
        })
    return emails


def get_email(email_id: str) -> Dict[str, Any]:
    """Fetch full body of one message."""
    svc = _gmail()
    msg = svc.users().messages().get(userId="me", id=email_id, format="full").execute()
    headers = msg.get("payload", {}).get("headers", [])
    body = _decode_body(msg.get("payload", {}))
    from_raw = _header(headers, "From")
    if "<" in from_raw:
        from_name = from_raw.split("<")[0].strip().strip('"')
        from_email = from_raw.split("<")[1].rstrip(">").strip()
    else:
        from_name = from_raw
        from_email = from_raw
    return {
        "id": email_id,
        "thread_id": msg.get("threadId", ""),
        "from": from_email,
        "from_name": from_name,
        "subject": _header(headers, "Subject"),
        "body": body,
        "received_at": _header(headers, "Date"),
        "labels": msg.get("labelIds", []),
        "urgency": _urgency(msg),
    }


def summarize(emails: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Deterministic summary of a list of email dicts."""
    if not emails:
        return {"summary": "No unread emails.", "bullets": [], "count": 0}
    bullets = []
    for e in emails:
        bullets.append(
            f"[{e.get('urgency','?').upper()}] {e['from_name']}: "
            f"{e['subject']} — {e['snippet'][:100]}"
        )
    high = [e for e in emails if e.get("urgency") == "high"]
    summary = (
        f"{len(emails)} unread email(s); {len(high)} high-urgency. "
        + (f"Most urgent: '{high[0]['subject']}' from {high[0]['from_name']}." if high else "")
    ).strip()
    return {
        "summary": summary,
        "bullets": bullets,
        "count": len(emails),
        "emails": emails,
        "most_urgent": high[0] if high else (emails[0] if emails else None),
    }


def stage_draft(
    to: str,
    subject: str,
    body: str,
    in_reply_to: Optional[str] = None,
    email_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Stage a draft locally — nothing is sent until commit_draft().

    If email_id is given (and in_reply_to is not), we look up the source
    message to populate `in_reply_to` with its RFC-822 Message-ID and
    capture `thread_id` so the commit ties the reply to the original thread.
    """
    # Drop any unresolved sentinels that leaked through from the planner.
    def _is_sentinel(v: Optional[str]) -> bool:
        return isinstance(v, str) and (
            v.startswith("from_search_result_") or v in ("most_urgent_from_summary", "resolve_from_most_urgent")
        )
    if _is_sentinel(email_id):
        email_id = None
    if _is_sentinel(thread_id):
        thread_id = None
    if _is_sentinel(in_reply_to):
        in_reply_to = None
    if _is_sentinel(to):
        to = ""

    if email_id and not (in_reply_to and thread_id):
        try:
            svc = _gmail()
            src = svc.users().messages().get(
                userId="me", id=email_id, format="metadata",
                metadataHeaders=["Message-ID", "Subject", "From"]
            ).execute()
            headers = src.get("payload", {}).get("headers", [])
            in_reply_to = in_reply_to or _header(headers, "Message-ID")
            thread_id = thread_id or src.get("threadId", "")
            src_subject = _header(headers, "Subject")
            src_from = _header(headers, "From")
            src_snippet = src.get("snippet", "")
        except Exception:
            src_subject = src_from = src_snippet = ""
    else:
        src_subject = src_from = src_snippet = ""

    staged_id = f"DRF-{uuid.uuid4().hex[:8]}"
    preview = {
        "to": to,
        "subject": subject,
        "body": body,
        "in_reply_to": in_reply_to,
        "thread_id": thread_id,
        "reply_to_email_id": email_id,
        "original_subject": src_subject,
        "original_from": src_from,
        "original_snippet": src_snippet,
    }
    STAGED_DRAFTS[staged_id] = preview
    return {
        "staged_id": staged_id,
        "preview": preview,
        "requires_consent": True,
        "consent_prompt": f"Send email to {to} · subject: {subject!r}?",
    }


def commit_draft(staged_id: str, consent_token: str) -> Dict[str, Any]:
    """Actually create the draft in Gmail (does NOT send — creates a Gmail draft)."""
    if staged_id not in STAGED_DRAFTS:
        raise KeyError(f"No staged draft: {staged_id}")
    if not consent_token:
        raise PermissionError("Consent token required.")
    preview = STAGED_DRAFTS.pop(staged_id)

    svc = _gmail()
    mime = MIMEText(preview["body"], "plain")
    mime["To"] = preview["to"]
    mime["Subject"] = preview["subject"]
    if preview.get("in_reply_to"):
        mime["In-Reply-To"] = preview["in_reply_to"]
        mime["References"] = preview["in_reply_to"]

    raw = base64.urlsafe_b64encode(mime.as_bytes()).decode()
    msg_body: Dict[str, Any] = {"raw": raw}
    tid = preview.get("thread_id")
    # Gmail thread IDs are lowercase hex strings. Anything else (e.g. an
    # unresolved planner sentinel) would 400 with "Invalid thread_id value".
    if isinstance(tid, str) and tid and all(c in "0123456789abcdef" for c in tid.lower()):
        msg_body["threadId"] = tid
    result = svc.users().drafts().create(
        userId="me", body={"message": msg_body}
    ).execute()

    draft_id = result.get("id", "")
    msg_id = result.get("message", {}).get("id", "")
    COMMITTED_DRAFTS[draft_id] = preview

    return {
        "message_id": msg_id,
        "draft_id": draft_id,
        "url": f"https://mail.google.com/mail/#drafts/{draft_id}",
        "to": preview["to"],
        "subject": preview["subject"],
        "sent_at": time.time(),
    }


def resolve_person(mention: str) -> Dict[str, Any]:
    """
    Resolve a person mention against Gmail contacts + recent senders.
    Falls back to the stub PEOPLE fixture if the Contacts API is unavailable.
    """
    import re

    m = (mention or "").strip().lower()
    if not m:
        return {"candidates": [], "best": None, "confidence": 0.0}

    # Try to pull recent senders from inbox as a cheap contacts source.
    try:
        svc = _gmail()
        resp = svc.users().messages().list(
            userId="me", q="in:inbox", maxResults=30
        ).execute()
        ids = [msg["id"] for msg in resp.get("messages", [])]

        seen: Dict[str, Dict[str, Any]] = {}
        for mid in ids[:20]:
            msg = svc.users().messages().get(
                userId="me", id=mid, format="metadata",
                metadataHeaders=["From"]
            ).execute()
            from_raw = _header(msg.get("payload", {}).get("headers", []), "From")
            if not from_raw or from_raw in seen:
                continue
            if "<" in from_raw:
                name = from_raw.split("<")[0].strip().strip('"')
                addr = from_raw.split("<")[1].rstrip(">").strip()
            else:
                name = from_raw
                addr = from_raw
            seen[addr] = {"name": name, "email": addr}

        candidates = []
        for addr, person in seen.items():
            name_l = person["name"].lower()
            addr_l = addr.lower()
            score = 0.0
            if m == addr_l or m == name_l:
                score = 1.0
            elif m in name_l or m in addr_l:
                score = 0.85
            else:
                ta = set(re.findall(r"\w+", m))
                tb = set(re.findall(r"\w+", name_l))
                if ta and tb:
                    overlap = len(ta & tb) / len(ta | tb)
                    if overlap >= 0.4:
                        score = 0.65
            if score > 0:
                candidates.append({
                    "id": addr,
                    "name": person["name"],
                    "email": addr,
                    "score": round(score, 2),
                })

        candidates.sort(key=lambda c: c["score"], reverse=True)
        best = candidates[0] if candidates else None
        confidence = best["score"] if best else 0.0
        if len(candidates) >= 2 and candidates[0]["score"] - candidates[1]["score"] < 0.1:
            confidence = min(confidence, 0.65)
        if best:
            return {"candidates": candidates, "best": best, "confidence": confidence}
    except Exception:
        pass  # Fall through to stub fixture

    # Fallback: stub PEOPLE fixture (keeps the harness working offline)
    from skills.email_tools import resolve_person as stub_resolve
    return stub_resolve(mention)
