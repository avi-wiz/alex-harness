"""Stub email tools for Alex.

Pure functions returning realistic synthetic data. Real Gmail API wiring
replaces these in the next step (per AGENTS.md rule #5).
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Static fixture data
# ---------------------------------------------------------------------------

PEOPLE: Dict[str, Dict[str, Any]] = {
    "PER-001": {
        "id": "PER-001",
        "name": "Priya Raman",
        "email": "priya.raman@wizcommerce.example",
        "aliases": ["boss", "my boss", "Priya", "Raman"],
        "relationship": "manager",
    },
    "PER-002": {
        "id": "PER-002",
        "name": "Jane Doe",
        "email": "jane.doe@acme.example",
        "aliases": ["Acme Corp", "Acme", "Jane", "Acme contact"],
        "relationship": "vendor",
    },
    "PER-003": {
        "id": "PER-003",
        "name": "Marcus Shaw",
        "email": "marcus@shawn-solutions.example",
        "aliases": ["Marcus", "Shaw", "Marcus Shaw", "Shaw N Solutions"],
        "relationship": "customer",
    },
    "PER-004": {
        "id": "PER-004",
        "name": "Eleanor Shaw",
        "email": "eleanor@shaw-industrial.example",
        "aliases": ["Eleanor", "Shaw Industrial"],
        "relationship": "customer",
    },
}


UNREAD_EMAILS: List[Dict[str, Any]] = [
    {
        "id": "MSG-1001",
        "thread_id": "THR-1001",
        "from": "priya.raman@wizcommerce.example",
        "from_name": "Priya Raman",
        "subject": "Q2 planning — need your inputs by Friday",
        "snippet": "Hey — can you send over your Q2 priority list before EOD Friday? "
                   "I want to align before the leadership review.",
        "received_at": "2026-05-05T08:14:00Z",
        "is_unread": True,
        "labels": ["INBOX", "IMPORTANT"],
        "urgency": "high",
    },
    {
        "id": "MSG-1002",
        "thread_id": "THR-1002",
        "from": "jane.doe@acme.example",
        "from_name": "Jane Doe",
        "subject": "Invoice INV-44182 — payment terms",
        "snippet": "Attaching invoice INV-44182 for $42,300. Per our terms, payment "
                   "is due within 15 days. Please confirm timing.",
        "received_at": "2026-05-05T07:02:00Z",
        "is_unread": True,
        "labels": ["INBOX"],
        "urgency": "medium",
    },
    {
        "id": "MSG-1003",
        "thread_id": "THR-1003",
        "from": "marcus@shawn-solutions.example",
        "from_name": "Marcus Shaw",
        "subject": "Follow-up on disputed invoice",
        "snippet": "Following up on the dispute we discussed last week. Can we set "
                   "a quick call next week?",
        "received_at": "2026-05-04T18:41:00Z",
        "is_unread": True,
        "labels": ["INBOX"],
        "urgency": "medium",
    },
    {
        "id": "MSG-1004",
        "thread_id": "THR-1004",
        "from": "noreply@calendly.example",
        "from_name": "Calendly",
        "subject": "New event scheduled: 30 min intro",
        "snippet": "Someone has scheduled a meeting with you on May 7 at 3:00pm.",
        "received_at": "2026-05-04T16:20:00Z",
        "is_unread": True,
        "labels": ["INBOX", "UPDATES"],
        "urgency": "low",
    },
]


# Process-local staging — mirrors fixtures.STAGED_TASKS pattern.
STAGED_DRAFTS: Dict[str, Dict[str, Any]] = {}
COMMITTED_DRAFTS: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_unread(max_results: int = 10) -> List[Dict[str, Any]]:
    return [e for e in UNREAD_EMAILS if e["is_unread"]][:max_results]


def get_email(email_id: str) -> Dict[str, Any]:
    for e in UNREAD_EMAILS:
        if e["id"] == email_id:
            body = (
                f"{e['snippet']}\n\n"
                f"(Synthetic body — Phase 0 stub. Replace with Gmail API in next step.)"
            )
            return {**e, "body": body}
    raise KeyError(f"No email found: {email_id}")


def summarize(emails: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not emails:
        return {"summary": "No unread emails to summarize.", "bullets": [], "count": 0}
    bullets = []
    for e in emails:
        bullets.append(
            f"[{e.get('urgency','?').upper()}] {e['from_name']}: {e['subject']} — {e['snippet'][:80]}"
        )
    high = [e for e in emails if e.get("urgency") == "high"]
    summary = (
        f"{len(emails)} unread email(s); "
        f"{len(high)} marked high-urgency. "
        + (f"Most urgent: {high[0]['subject']!r} from {high[0]['from_name']}." if high else "")
    ).strip()
    return {"summary": summary, "bullets": bullets, "count": len(emails), "emails": emails}


def stage_draft(
    to: str,
    subject: str,
    body: str,
    in_reply_to: Optional[str] = None,
) -> Dict[str, Any]:
    staged_id = f"DRF-{uuid.uuid4().hex[:8]}"
    preview = {
        "to": to,
        "subject": subject,
        "body": body,
        "in_reply_to": in_reply_to,
    }
    STAGED_DRAFTS[staged_id] = preview
    return {
        "staged_id": staged_id,
        "preview": preview,
        "requires_consent": True,
        "consent_prompt": f"Send email to {to} with subject {subject!r}?",
    }


def commit_draft(staged_id: str, consent_token: str) -> Dict[str, Any]:
    if staged_id not in STAGED_DRAFTS:
        raise KeyError(f"No staged draft: {staged_id}")
    if not consent_token:
        raise PermissionError("Consent token required to send a staged draft.")
    preview = STAGED_DRAFTS.pop(staged_id)
    msg_id = f"MSG-{uuid.uuid4().hex[:6].upper()}"
    COMMITTED_DRAFTS[msg_id] = preview
    return {
        "message_id": msg_id,
        "url": f"https://mail.example/inbox/{msg_id}",
        "to": preview["to"],
        "subject": preview["subject"],
        "sent_at": time.time(),
    }


def resolve_person(mention: str) -> Dict[str, Any]:
    """Fuzzy-resolve a person mention. Same shape as Kai's entity.resolve."""
    m = (mention or "").strip().lower()
    if not m:
        return {"candidates": [], "best": None, "confidence": 0.0}

    candidates: List[Dict[str, Any]] = []
    for p in PEOPLE.values():
        names = [p["name"], p["email"]] + p.get("aliases", [])
        score = 0.0
        for n in names:
            n_l = n.lower()
            if m == n_l:
                score = max(score, 1.0)
            elif m in n_l or n_l in m:
                score = max(score, 0.85)
            elif _token_overlap(m, n_l) >= 0.5:
                score = max(score, 0.65)
        if score > 0:
            candidates.append({
                "id": p["id"],
                "name": p["name"],
                "email": p["email"],
                "score": round(score, 2),
            })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    best = candidates[0] if candidates else None
    confidence = best["score"] if best else 0.0
    if len(candidates) >= 2 and candidates[0]["score"] - candidates[1]["score"] < 0.1:
        confidence = min(confidence, 0.65)

    return {"candidates": candidates, "best": best, "confidence": confidence}


def _token_overlap(a: str, b: str) -> float:
    ta = set(re.findall(r"\w+", a))
    tb = set(re.findall(r"\w+", b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)
