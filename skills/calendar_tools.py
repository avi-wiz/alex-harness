"""Real Google Calendar API tools for Alex.

Shares the same credential flow as google_api_tools.py.
Staged events live in process memory until commit_event() is called.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOKEN_PATH = _REPO_ROOT / "token.json"

SCOPES = [
    "https://mail.google.com/",
    "https://www.googleapis.com/auth/calendar",
]

STAGED_EVENTS: Dict[str, Dict[str, Any]] = {}
COMMITTED_EVENTS: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Auth (mirrors google_api_tools._get_credentials)
# ---------------------------------------------------------------------------

def _get_credentials() -> Credentials:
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


def _calendar():
    return build("calendar", "v3", credentials=_get_credentials(), cache_discovery=False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_upcoming(days: int = 7) -> List[Dict[str, Any]]:
    svc = _calendar()
    now = datetime.now(timezone.utc).isoformat()
    resp = svc.events().list(
        calendarId="primary",
        timeMin=now,
        maxResults=10,
        singleEvents=True,
        orderBy="startTime",
    ).execute()
    events = []
    for e in resp.get("items", []):
        start = e.get("start", {})
        end = e.get("end", {})
        events.append({
            "id": e.get("id", ""),
            "title": e.get("summary", "(no title)"),
            "start": start.get("dateTime") or start.get("date", ""),
            "end": end.get("dateTime") or end.get("date", ""),
            "attendees": [a.get("email", "") for a in e.get("attendees", [])],
            "description": e.get("description", ""),
            "url": e.get("htmlLink", ""),
        })
    return events


def stage_event(
    title: str,
    start: str,
    end: str,
    attendees: Optional[List[str]] = None,
    description: str = "",
) -> Dict[str, Any]:
    staged_id = f"EVT-STG-{uuid.uuid4().hex[:8]}"
    preview = {
        "title": title,
        "start": start,
        "end": end,
        "attendees": attendees or [],
        "description": description,
    }
    STAGED_EVENTS[staged_id] = preview
    return {
        "staged_id": staged_id,
        "preview": preview,
        "requires_consent": True,
        "consent_prompt": f"Create calendar event '{title}' starting {start}?",
    }


def commit_event(staged_id: str, consent_token: str) -> Dict[str, Any]:
    if staged_id not in STAGED_EVENTS:
        raise KeyError(f"No staged event: {staged_id}")
    if not consent_token:
        raise PermissionError("Consent token required.")
    preview = STAGED_EVENTS.pop(staged_id)

    svc = _calendar()

    def _dt(iso: str) -> Dict[str, str]:
        # Accept both date-only (YYYY-MM-DD) and full ISO datetime.
        if "T" in iso:
            return {"dateTime": iso, "timeZone": "UTC"}
        return {"date": iso}

    body: Dict[str, Any] = {
        "summary": preview["title"],
        "start": _dt(preview["start"]),
        "end": _dt(preview["end"]),
    }
    if preview.get("description"):
        body["description"] = preview["description"]
    if preview.get("attendees"):
        body["attendees"] = [{"email": a} for a in preview["attendees"]]

    result = svc.events().insert(calendarId="primary", body=body).execute()
    event_id = result.get("id", "")
    url = result.get("htmlLink", f"https://calendar.google.com/calendar/event?eid={event_id}")
    COMMITTED_EVENTS[event_id] = preview

    return {
        "event_id": event_id,
        "url": url,
        "title": preview["title"],
        "start": preview["start"],
        "committed_at": time.time(),
    }
