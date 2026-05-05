"""Alex skill implementations.

Each function signature: fn(params: dict, trace: ExecutionTrace) -> dict

Email/calendar skills delegate to google_api_tools (real Gmail/Calendar API)
with automatic fallback to the stub email_tools/calendar_tools when the
Google libraries are not installed or token.json is missing.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, TYPE_CHECKING

# === ALEX UPDATE === prefer real Google API; fall back to stubs gracefully.
try:
    from skills import google_api_tools as _email_impl
    from skills import calendar_tools as _cal_impl
    _USING_REAL_API = True
except Exception:
    from skills import email_tools as _email_impl   # type: ignore[assignment]
    from skills import calendar_tools as _cal_impl  # type: ignore[assignment]
    _USING_REAL_API = False


if TYPE_CHECKING:
    from harness import ExecutionTrace

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRACES_DIR = _REPO_ROOT / "traces"
_ARTIFACTS_DIR = _REPO_ROOT / "artifacts"


# ---------------------------------------------------------------------------
# Demo queries
# ---------------------------------------------------------------------------

DEMO_QUERIES = [
    "Summarize my unread emails from my boss",
    "Draft a reply to the invoice from Acme Corp saying we'll pay next week",
    "Create a calendar event for follow-up call with Marcus Shaw next Tuesday at 10am",
    "Summarize unread emails and draft reply to the most urgent one",
]


# ---------------------------------------------------------------------------
# Email skills
# ---------------------------------------------------------------------------

def skill_person_resolve(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    return _email_impl.resolve_person(params.get("mention", ""))


def skill_email_list_unread(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    max_results = int(params.get("max_results", 10))
    sender_filter = params.get("from")
    if _USING_REAL_API:
        emails = _email_impl.list_unread(max_results=max_results, sender_filter=sender_filter)
    else:
        emails = _email_impl.list_unread(max_results=max_results)
        if sender_filter:
            sf = sender_filter.lower()
            emails = [e for e in emails if sf in e["from"].lower() or sf in e["from_name"].lower()]
    return {"emails": emails, "count": len(emails)}


def skill_email_get(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    return {"email": _email_impl.get_email(params["email_id"])}


def skill_email_summarize(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    emails = params.get("emails")
    if emails is None:
        sender = params.get("from")
        if _USING_REAL_API:
            emails = _email_impl.list_unread(max_results=10, sender_filter=sender)
        else:
            emails = _email_impl.list_unread()
            if sender:
                sf = sender.lower()
                emails = [e for e in emails if sf in e["from"].lower() or sf in e["from_name"].lower()]
    return _email_impl.summarize(emails)


def skill_email_stage_draft(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    kwargs = dict(
        to=params["to"],
        subject=params.get("subject", "(no subject)"),
        body=params.get("body", ""),
        in_reply_to=params.get("in_reply_to"),
    )
    if _USING_REAL_API:
        kwargs["email_id"] = params.get("email_id")
        kwargs["thread_id"] = params.get("thread_id")
    return _email_impl.stage_draft(**kwargs)


def skill_email_search(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    if not _USING_REAL_API or not hasattr(_email_impl, "search_emails"):
        return {"emails": [], "count": 0, "note": "search not available without real Gmail API"}
    emails = _email_impl.search_emails(
        query=params.get("query", ""),
        max_results=int(params.get("max_results", 5)),
    )
    return {"emails": emails, "count": len(emails)}


def skill_email_commit_draft(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    return _email_impl.commit_draft(
        staged_id=params["staged_id"],
        consent_token=params.get("consent_token", ""),
    )


# ---------------------------------------------------------------------------
# Calendar skills
# ---------------------------------------------------------------------------

def skill_calendar_list_upcoming(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    days = int(params.get("days", 7))
    return {"events": _cal_impl.list_upcoming(days=days)}


def skill_calendar_stage_event(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    return _cal_impl.stage_event(
        title=params["title"],
        start=params["start"],
        end=params.get("end", params["start"]),
        attendees=params.get("attendees", []),
        description=params.get("description", ""),
    )


def skill_calendar_commit_event(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    return _cal_impl.commit_event(
        staged_id=params["staged_id"],
        consent_token=params.get("consent_token", ""),
    )


# ---------------------------------------------------------------------------
# Meta: artifact persistence
# ---------------------------------------------------------------------------

def skill_artifact_save(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    """Persist a surface as pretty JSON + Markdown under artifacts/<trace_id>/."""
    trace_id = params.get("trace_id") or "untraced"
    surface = params.get("surface") or {}

    out_dir = _ARTIFACTS_DIR / trace_id
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "surface.json"
    md_path = out_dir / "surface.md"

    json_path.write_text(json.dumps(surface, indent=2, default=str))
    md_path.write_text(_surface_to_markdown(surface, trace_id))

    return {
        "artifact_path": str(out_dir),
        "url": f"file://{out_dir}",
        "files": [str(json_path), str(md_path)],
    }


def _surface_to_markdown(surface: Dict[str, Any], trace_id: str) -> str:
    lines: List[str] = []
    lines.append(f"# Alex Surface · `{trace_id}`")
    lines.append("")
    lines.append(f"**Query:** {surface.get('query','—')}")
    intents = surface.get("intents") or []
    if intents:
        chips = ", ".join(f"`{i['type']}` ({i['confidence']:.0%})" for i in intents)
        lines.append(f"**Intents:** {chips}")
    lines.append(f"**Multi-intent:** {surface.get('is_multi_intent', False)}")
    lines.append("")

    for branch, data in (surface.get("branches") or {}).items():
        lines.append(f"## Branch · `{branch}`")
        lines.append("")
        if not isinstance(data, dict):
            lines.append(f"```\n{data}\n```\n")
            continue

        if data.get("needs_clarification"):
            lines.append(f"> ⚠️  **Clarification needed:** {data.get('clarification_prompt','')}")
            lines.append("")
            continue

        if "staged_id" in data or data.get("requires_consent"):
            preview = data.get("preview") or {}
            lines.append(f"**Staged action** `{data.get('staged_id','—')}`")
            for k, v in preview.items():
                lines.append(f"- **{k}:** {v}")
            if data.get("committed"):
                c = data["committed"]
                ident = c.get("message_id") or c.get("event_id") or "—"
                lines.append(f"- ✅ **Committed:** `{ident}` → {c.get('url','')}")
            lines.append("")
            continue

        inner = data.get("result") if "result" in data else data
        if isinstance(inner, dict) and "emails" in inner:
            lines.append(f"### 📬 {inner.get('count', len(inner.get('emails',[])))} email(s)")
            for e in inner.get("emails", []):
                lines.append(f"- **{e.get('from_name','—')}** — {e.get('subject','—')}  "
                             f"_{e.get('snippet','')[:120]}_")
            if inner.get("summary"):
                lines.append("")
                lines.append(f"> {inner['summary']}")
            lines.append("")
            continue

        if isinstance(inner, dict) and "event_id" in inner:
            lines.append(f"### 📅 Event `{inner['event_id']}`")
            lines.append(f"- **Title:** {inner.get('title','—')}")
            lines.append(f"- **Start:** {inner.get('start','—')}")
            lines.append(f"- {inner.get('url','')}")
            lines.append("")
            continue

        lines.append("```json")
        lines.append(json.dumps(data, indent=2, default=str))
        lines.append("```")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Meta: trace analysis (domain-agnostic, unchanged from Kai)
# ---------------------------------------------------------------------------

def skill_trace_analyze(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    limit = int(params.get("limit", 5))
    trace_files = sorted(
        _TRACES_DIR.glob("trc_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:limit]

    if not trace_files:
        return {"suggestions": [], "new_rules": [], "analyzed_count": 0}

    traces: List[Dict[str, Any]] = []
    for tf in trace_files:
        try:
            traces.append(json.loads(tf.read_text()))
        except Exception:
            continue

    suggestions: List[Dict[str, Any]] = []
    new_rules: List[Dict[str, Any]] = []

    skill_latencies: Dict[str, List[float]] = {}
    error_counts: Counter = Counter()
    clarification_count = 0
    consent_count = 0

    for t in traces:
        for s in t.get("steps", []):
            kind = s.get("kind")
            label = s.get("label", "")
            if kind == "skill_call" and s.get("latency_ms") is not None:
                skill_latencies.setdefault(label, []).append(float(s["latency_ms"]))
            if s.get("status") == "error":
                error_counts[label] += 1
            if kind == "consent":
                consent_count += 1
            out = s.get("output") or {}
            if isinstance(out, dict) and out.get("needs_clarification"):
                clarification_count += 1

    for label, lats in skill_latencies.items():
        lats_sorted = sorted(lats)
        p90 = lats_sorted[int(len(lats_sorted) * 0.9)] if lats_sorted else 0.0
        if p90 > 200:
            suggestions.append({
                "kind": "performance",
                "skill": label,
                "p90_ms": round(p90, 1),
                "message": f"{label} p90={p90:.0f}ms — consider caching or parallelizing.",
            })

    if error_counts:
        for label, count in error_counts.most_common(3):
            suggestions.append({
                "kind": "reliability",
                "skill": label,
                "count": count,
                "message": f"{label} failed {count}× in last {len(traces)} traces — add retry hook or fallback.",
            })

    if clarification_count >= 2:
        suggestions.append({
            "kind": "ux",
            "message": f"{clarification_count} clarifications fired — person resolver could "
                       "pre-rank by recent correspondence.",
        })
        new_rules.append({
            "rule_number": "next",
            "text": (
                "When person resolution returns multiple candidates with score-delta < 0.10, "
                "prefer the one with the most recent inbox activity and surface the others as "
                "'Did you also mean…?' chips instead of blocking with a clarification gate."
            ),
            "rationale": f"Observed {clarification_count} clarifications across last {len(traces)} traces.",
        })

    if consent_count >= 3:
        suggestions.append({
            "kind": "workflow",
            "message": f"{consent_count} consent prompts in window — consider an 'always-confirm' "
                       "explicit toggle per recipient for low-risk repeat sends.",
        })

    hook_calls = sum(
        1 for t in traces for s in t.get("steps", []) if s.get("kind") == "hook"
    )
    if hook_calls == 0:
        suggestions.append({
            "kind": "instrumentation",
            "message": "No hook steps detected in recent traces — verify pre/post hooks are firing.",
        })

    return {
        "suggestions": suggestions,
        "new_rules": new_rules,
        "analyzed_count": len(traces),
        "window_trace_ids": [t.get("trace_id") for t in traces],
    }


# ---------------------------------------------------------------------------
# Meta: evaluator (rubric adapted to email/calendar shapes)
# ---------------------------------------------------------------------------

def skill_evaluator_score_response(params: Dict[str, Any], trace: "ExecutionTrace") -> Dict[str, Any]:
    surface = params.get("surface") or {}
    query = (params.get("query") or "").strip()
    trace_summary = params.get("trace_summary") or {}

    branches = surface.get("branches") or {}
    intents = surface.get("intents") or []
    is_multi = bool(surface.get("is_multi_intent"))

    rubric: Dict[str, Dict[str, Any]] = {}

    completeness_ok = bool(intents) and len(branches) >= len(intents)
    rubric["completeness"] = {
        "ok": completeness_ok,
        "weight": 25,
        "detail": f"{len(branches)} branch(es) for {len(intents)} intent(s)",
    }

    # Structure: at least one branch must yield a recognizable Alex shape.
    structure_ok = False
    for data in branches.values():
        if not isinstance(data, dict):
            continue
        inner = data.get("result", data)
        if (
            "emails" in inner
            or "event_id" in inner
            or "events" in inner
            or data.get("staged_id")
            or data.get("needs_clarification")
            or data.get("committed")
        ):
            structure_ok = True
            break
    rubric["structure"] = {
        "ok": structure_ok,
        "weight": 25,
        "detail": "branch payload matches a known email/calendar surface shape",
    }

    # Consent compliance: AGENTS.md rule #1 — never send/create without staging first.
    consent_ok = True
    consent_detail = "no writes — not applicable"
    saw_write = False
    for data in branches.values():
        if not isinstance(data, dict):
            continue
        if data.get("committed") or data.get("staged_id") or data.get("requires_consent"):
            saw_write = True
            if data.get("committed") and not data.get("staged_id"):
                consent_ok = False
                consent_detail = "committed action missing staged_id — AGENTS.md rule #1 violation"
                break
    if saw_write and consent_ok:
        consent_detail = "writes were staged (or committed via prior staged_id)"
    rubric["consent_compliance"] = {
        "ok": consent_ok,
        "weight": 30,
        "detail": consent_detail,
    }

    skills_called = trace_summary.get("skills_called") or []
    trace_ok = bool(trace_summary) and len(skills_called) >= 1
    rubric["trace_first"] = {
        "ok": trace_ok,
        "weight": 10,
        "detail": f"{len(skills_called)} skill call(s) recorded",
    }

    multi_ok = (not is_multi) or len(branches) >= 2
    rubric["multi_intent"] = {
        "ok": multi_ok,
        "weight": 10,
        "detail": (
            f"multi-intent → {len(branches)} branches"
            if is_multi else "single-intent query"
        ),
    }

    earned = sum(r["weight"] for r in rubric.values() if r["ok"])
    total_weight = sum(r["weight"] for r in rubric.values()) or 100
    raw_score = round((earned / total_weight) * 100)

    if all(r["ok"] for r in rubric.values()):
        raw_score = max(raw_score, 92)

    failures = [k for k, r in rubric.items() if not r["ok"]]
    if not failures:
        feedback = (
            "✓ Surface is complete, well-structured, and consent-compliant. "
            f"All {len(rubric)} rubric dimensions passed."
        )
    else:
        feedback = "Issues: " + "; ".join(
            f"{k} — {rubric[k]['detail']}" for k in failures
        )

    return {
        "score": int(raw_score),
        "feedback": feedback,
        "rubric": rubric,
        "query": query,
    }
