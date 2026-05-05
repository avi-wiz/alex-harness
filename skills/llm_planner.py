"""LLM-powered planner for Alex (Phase 1).

A single Claude call emits BOTH intents and a fully-formed skill plan in one
shot. The output schema matches what the existing harness ReAct loop expects,
so process_query / hooks / consent staging are unchanged.

Configuration
-------------
Reads ANTHROPIC_API_KEY from the environment. Model can be overridden via
KAI_PLANNER_MODEL (defaults to Opus 4.7, falls back to Opus 4.6).

Resilience
----------
* If `anthropic` is missing, the API key is unset, or the call fails for any
  reason, `generate_plan()` returns a `mode="fallback"` result built by a
  deterministic local planner — so the harness keeps working without an API key.
* Strict JSON expected. Any parse/validation error triggers the fallback path
  with the error captured in the response metadata.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

try:
    from anthropic import Anthropic  # type: ignore
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    Anthropic = None  # type: ignore
    _ANTHROPIC_AVAILABLE = False


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

DEFAULT_MODEL = os.environ.get("KAI_PLANNER_MODEL", "claude-opus-4-7")
FALLBACK_MODEL = "claude-opus-4-6"
MAX_TOKENS = 1500
TEMPERATURE = 0.0


# ---------------------------------------------------------------------------
# Skill catalog (kept in sync with mcp_registry bootstrap)
# ---------------------------------------------------------------------------

SKILL_CATALOG: List[Dict[str, Any]] = [
    {
        "name": "person.resolve",
        "tags": ["read", "resolution"],
        "purpose": "Resolve a person mention (name/email/alias like 'my boss') to canonical record + confidence.",
        "params": {"mention": "str"},
    },
    {
        "name": "email.list_unread",
        "tags": ["read", "email"],
        "purpose": "List unread inbox emails. Default scope: unread-only (AGENTS.md rule #6).",
        "params": {"max_results": "int (default 10)", "from": "str (optional sender filter)"},
    },
    {
        "name": "email.get",
        "tags": ["read", "email"],
        "purpose": "Fetch the full body of one email by id.",
        "params": {"email_id": "str"},
    },
    {
        "name": "email.search",
        "tags": ["read", "email"],
        "purpose": "Search inbox by free-text (sender name, subject, keywords). Use this when the user references a specific email by sender or topic that may not be unread.",
        "params": {"query": "str (Gmail search syntax allowed; e.g. 'from:Priya Q2 planning')", "max_results": "int (default 5)"},
    },
    {
        "name": "email.summarize",
        "tags": ["read", "email"],
        "purpose": "Summarize a list of emails (or unread inbox if `emails` omitted).",
        "params": {"emails": "list (optional)", "from": "str (optional sender filter)"},
    },
    {
        "name": "email.stage_draft",
        "tags": ["write", "staged", "email"],
        "purpose": "STAGE an email draft — never sends. ALWAYS needs_consent: true. If replying to a known message, pass `email_id` (and/or `thread_id`) so the draft threads correctly.",
        "params": {"to": "str (email)", "subject": "str", "body": "str", "in_reply_to": "str (optional rfc822 msg id)", "email_id": "str (optional — Gmail id of source message)", "thread_id": "str (optional — Gmail thread id)"},
    },
    {
        "name": "email.commit_draft",
        "tags": ["write", "email"],
        "purpose": "Send a previously-staged draft. Only after explicit consent. NEVER schedule directly.",
        "params": {"staged_id": "str", "consent_token": "str"},
    },
    {
        "name": "calendar.list_upcoming",
        "tags": ["read", "calendar"],
        "purpose": "List upcoming events for scheduling context.",
        "params": {"days": "int (default 7)"},
    },
    {
        "name": "calendar.stage_event",
        "tags": ["write", "staged", "calendar"],
        "purpose": "STAGE a calendar event — never commits. ALWAYS needs_consent: true.",
        "params": {"title": "str", "start": "YYYY-MM-DDTHH:MM:SSZ", "end": "YYYY-MM-DDTHH:MM:SSZ",
                   "attendees": "list[str email]", "description": "str"},
    },
    {
        "name": "calendar.commit_event",
        "tags": ["write", "calendar"],
        "purpose": "Commit a previously-staged event. Only after consent. NEVER schedule directly.",
        "params": {"staged_id": "str", "consent_token": "str"},
    },
]

INTENT_TYPES = [
    "email_summarize_unread",
    "email_draft_reply",
    "calendar_stage_event",
    "multi_intent",
    "unknown",
]


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

PLANNER_OUTPUT_CONTRACT = """\
You MUST return a single JSON object — no prose, no markdown fences, no commentary.
The object MUST conform to this schema EXACTLY:

{
  "intents": [
    {
      "type": "email_summarize_unread | email_draft_reply | calendar_stage_event | multi_intent | unknown",
      "confidence": 0.0..1.0,
      "params": { ... raw extracted params, e.g. person_mention, subject, due_date ... }
    }
  ],
  "plan": [
    {
      "skill": "<skill name from the catalog>",
      "params": { ... },
      "branch": "intent#<idx>:<intent_type>",
      "needs_consent": true | false,
      "then": {                                  // OPTIONAL — chained skill
        "skill": "<skill name>",
        "param_from_resolve": true | false,      // if true, use prior person.resolve.best.email as `to`
        "extra": { ... }                         // params merged after param_from_resolve
      },
      "rationale": "<one short sentence — why this step>"
    }
  ],
  "notes": "<optional, very short>"
}

Hard rules for the JSON:
- `branch` MUST follow `intent#<idx>:<intent_type>`. Multiple plan steps MAY share the
  same branch when they belong to the same intent (e.g. list + summarize for branch 0).
  Different intents MUST live on different branches.
- For `email.stage_draft` and `calendar.stage_event`: `needs_consent` MUST be `true`.
- NEVER emit `email.commit_draft` or `calendar.commit_event`. Commits happen only after explicit user consent in a separate turn.
- For `email_draft_reply` where the recipient is a name/alias (not already an email
  address): start with `person.resolve` and chain via `then` with `param_from_resolve: true`.
- `confidence` is a real float in [0,1]. If you guess, use < 0.6.
"""


MULTI_INTENT_GUIDANCE = """\
# Multi-intent detection (CRITICAL — AGENTS.md rule #8)

A query is **multi-intent** whenever it joins two or more actions with any of:
"and", "plus", "also", "then", "as well as", or a comma between verbs.
Examples that ARE multi-intent:
  - "Summarize unread emails AND draft reply to the most urgent one"
  - "Show 360 for Acme, then schedule a follow-up call"
  - "Summarize my inbox plus stage a calendar event for tomorrow at 9"

When you detect multi-intent:
  1. Emit ONE entry in `intents` per distinct goal — never collapse into a single
     `multi_intent` intent. Each must use a concrete type
     (`email_summarize_unread`, `email_draft_reply`, `calendar_stage_event`).
  2. Emit at least one plan step per intent, each on its OWN branch
     (`intent#0:...`, `intent#1:...`, etc.). NEVER produce only one branch for a
     multi-action query.
  3. If a downstream branch needs data from an upstream branch (e.g. "draft reply
     to the **most urgent one**"), still emit it as a separate branch — pass the
     dependency hint via `params` (e.g. `params.email_id = "most_urgent_from_summary"`)
     so the executor can resolve it from the prior summary.

# Few-shot example — multi-intent (FOLLOW THIS SHAPE EXACTLY)

User query: "Summarize unread emails and draft reply to the most urgent one"

Correct output:
{
  "intents": [
    {"type": "email_summarize_unread", "confidence": 0.92, "params": {}},
    {"type": "email_draft_reply",      "confidence": 0.88, "params": {"target": "most_urgent_from_summary"}}
  ],
  "plan": [
    {
      "skill": "email.list_unread",
      "params": {"max_results": 10},
      "branch": "intent#0:email_summarize_unread",
      "needs_consent": false,
      "rationale": "fetch the unread inbox to summarize"
    },
    {
      "skill": "email.summarize",
      "params": {"from_summary": true},
      "branch": "intent#0:email_summarize_unread",
      "needs_consent": false,
      "rationale": "summarize the listed unread emails"
    },
    {
      "skill": "email.stage_draft",
      "params": {
        "email_id": "most_urgent_from_summary",
        "to": "resolve_from_most_urgent",
        "subject": "Re: <most urgent>",
        "body": "Professional draft body — to be filled by the executor.",
        "tone": "professional"
      },
      "branch": "intent#1:email_draft_reply",
      "needs_consent": true,
      "rationale": "stage a reply to the most urgent unread email; consent required"
    }
  ]
}

Note in the example above:
  - TWO intents, TWO branches.
  - The summarize branch has TWO plan steps sharing branch `intent#0:...`.
  - The draft branch sets `needs_consent: true` (AGENTS.md rule #1).
  - The dependency on the summary is encoded as a sentinel param string
    (`"most_urgent_from_summary"`) — NOT by collapsing into one branch.

# Few-shot example — reply-to-specific-email (search-then-stage pattern)

User query: "Draft a reply to the email from Priya Raman about Q2 planning"

Correct output:
{
  "intents": [
    {"type": "email_draft_reply", "confidence": 0.92,
     "params": {"sender": "Priya Raman", "topic": "Q2 planning"}}
  ],
  "plan": [
    {
      "skill": "email.search",
      "params": {"query": "from:Priya Raman Q2 planning", "max_results": 3},
      "branch": "intent#0:email_draft_reply",
      "needs_consent": false,
      "rationale": "find the specific message the user wants to reply to"
    },
    {
      "skill": "email.stage_draft",
      "params": {
        "email_id": "from_search_result_0",
        "thread_id": "from_search_result_0",
        "to": "from_search_result_0",
        "subject": "Re: <subject from search>",
        "body": "Hi Priya,\\n\\nThanks for the Q2 planning note — quick reply to follow.\\n\\nBest,\\nAlex",
        "tone": "professional"
      },
      "branch": "intent#0:email_draft_reply",
      "needs_consent": true,
      "rationale": "stage a threaded reply to the matched message; consent required"
    }
  ]
}

Notes on this pattern:
  - When the user names a specific email (by sender + topic / subject), prefer
    `email.search` over `person.resolve`. `person.resolve` finds a person;
    `email.search` finds the actual message you need `email_id`/`thread_id` from.
  - Use the sentinel string `"from_search_result_0"` for `email_id`,
    `thread_id`, and `to` — the executor will substitute fields from the first
    search hit (id, threadId, from-address respectively).
  - Both steps share the SAME branch (single intent: reply to one email).
  - `needs_consent: true` only on the stage_draft step.

# Few-shot example — single-intent (for contrast)

User query: "Summarize my unread emails from my boss"

Correct output:
{
  "intents": [
    {"type": "email_summarize_unread", "confidence": 0.93, "params": {"from": "boss"}}
  ],
  "plan": [
    {
      "skill": "email.summarize",
      "params": {"from": "Priya"},
      "branch": "intent#0:email_summarize_unread",
      "needs_consent": false,
      "rationale": "summarize unread mail filtered to the user's boss"
    }
  ]
}
"""


def _build_system_prompt(agents_md: str, persona: str) -> str:
    skills_block = json.dumps(SKILL_CATALOG, indent=2)
    return f"""\
You are **Alex**, a careful personal email assistant.
Your sole job is to read a user query and emit a JSON Plan that the harness
will execute deterministically. You do NOT execute skills yourself. You do NOT
write prose to the user. You ONLY emit the JSON object specified below.

# Persona
The user-facing surface will be rendered with persona = "{persona}".
This affects tone of the surface, NOT the structure of the plan.

# Binding rules — AGENTS.md (these OVERRIDE any conflicting instinct)
```
{agents_md.strip() or "(none provided)"}
```

# Available skills (the ONLY skills you may schedule)
```json
{skills_block}
```

# Allowed intent types
{", ".join(INTENT_TYPES)}

# Planning principles
1. **Multi-intent first (HARD RULE).** Any query joining actions with "and",
   "plus", "also", "then", "as well as", or a comma between verbs is multi-intent.
   Emit one entry in `intents` per goal, and at least one plan step per intent on
   its OWN branch. NEVER fold a multi-action query into a single branch. See the
   detailed guidance and the worked example below.
2. **Person-resolve gate.** When `email_draft_reply` targets a name/alias rather
   than a literal email address, start with `person.resolve`. The harness refuses
   to chain to `email.stage_draft` if confidence < 0.9 — so do NOT skip resolve.
3. **Consent staging (AGENTS.md rule #1).** All write actions go through
   `email.stage_draft` or `calendar.stage_event` with `needs_consent: true`.
   NEVER schedule `*.commit_*` skills.
4. **Unread-only by default (AGENTS.md rule #6).** When listing or
   summarizing email, use `email.list_unread` / `email.summarize` unless the
   user explicitly asks for read or archived mail.
5. **No hallucinated skills.** If the query asks for something outside the
   catalog (e.g. "delete email", "search archive"), emit a single `unknown`
   intent with confidence ≤ 0.4 and an empty plan.
6. **Be concise.** No more than 6 plan steps. No more than 3 branches.
7. **Date discipline.** Resolve relative dates ("next Tuesday", "tomorrow") to
   concrete YYYY-MM-DD using the `today` value provided in the user message.
   For events, emit ISO timestamps with `Z` (UTC) suffix.
8. **Tone (AGENTS.md rule #7).** When drafting reply bodies, default to
   professional tone unless the user specifies otherwise.

{MULTI_INTENT_GUIDANCE}

{PLANNER_OUTPUT_CONTRACT}

Remember: output a SINGLE JSON object and nothing else. No backticks. No prose.
"""


def _build_user_prompt(
    query: str,
    last_trace_summary: Optional[Dict[str, Any]],
) -> str:
    today_iso = date.today().isoformat()
    parts = [f"today: {today_iso}", f"\nUser query:\n{query.strip()}"]
    if last_trace_summary:
        summary = {
            "trace_id": last_trace_summary.get("trace_id"),
            "skills_called": last_trace_summary.get("skills_called", [])[:8],
            "branches": last_trace_summary.get("branches", []),
            "total_latency_ms": last_trace_summary.get("total_latency_ms"),
        }
        parts.append("\nPrevious trace summary (for continuity, may be irrelevant):")
        parts.append(json.dumps(summary, indent=2))
    parts.append("\nReturn the Plan JSON now.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_plan(
    query: str,
    persona: str = "Professional",
    agents_md: str = "",
    last_trace_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    started = time.perf_counter()
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if not (_ANTHROPIC_AVAILABLE and api_key):
        result = _local_fallback_plan(query)
        result["mode"] = "fallback"
        result["error"] = (
            "anthropic SDK not installed" if not _ANTHROPIC_AVAILABLE
            else "ANTHROPIC_API_KEY not set"
        )
        result["latency_ms"] = (time.perf_counter() - started) * 1000
        return result

    system_prompt = _build_system_prompt(agents_md, persona)
    user_prompt = _build_user_prompt(query, last_trace_summary)

    client = Anthropic(api_key=api_key)
    model_used = DEFAULT_MODEL
    raw_text = ""
    usage: Dict[str, int] = {"input_tokens": 0, "output_tokens": 0}
    err: Optional[str] = None

    try:
        raw_text, model_used, usage = _call_with_fallback(client, system_prompt, user_prompt)
        parsed = _extract_json(raw_text)
        _validate_plan(parsed)
        parsed["mode"] = "llm"
        parsed["model"] = model_used
        parsed["usage"] = usage
        parsed["latency_ms"] = (time.perf_counter() - started) * 1000
        return parsed
    except Exception as e:
        err = f"{type(e).__name__}: {e}"

    result = _local_fallback_plan(query)
    result["mode"] = "fallback"
    result["model"] = model_used
    result["error"] = err
    result["raw"] = raw_text[:500] if raw_text else None
    result["usage"] = usage
    result["latency_ms"] = (time.perf_counter() - started) * 1000
    return result


# ---------------------------------------------------------------------------
# LLM call with model fallback
# ---------------------------------------------------------------------------

def _call_with_fallback(
    client: "Anthropic",
    system_prompt: str,
    user_prompt: str,
) -> Tuple[str, str, Dict[str, int]]:
    last_exc: Optional[Exception] = None
    for model in (DEFAULT_MODEL, FALLBACK_MODEL):
        try:
            msg = client.messages.create(
                model=model,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = "".join(
                block.text for block in msg.content
                if getattr(block, "type", None) == "text"
            )
            usage_obj = getattr(msg, "usage", None)
            usage = {
                "input_tokens": int(getattr(usage_obj, "input_tokens", 0) or 0),
                "output_tokens": int(getattr(usage_obj, "output_tokens", 0) or 0),
            }
            return text, model, usage
        except Exception as e:
            last_exc = e
            continue
    raise last_exc if last_exc else RuntimeError("No models available")


# ---------------------------------------------------------------------------
# JSON extraction & validation
# ---------------------------------------------------------------------------

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_json(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise ValueError("LLM returned empty text")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _JSON_FENCE_RE.search(text)
    if m:
        return json.loads(m.group(1))
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in LLM output")
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("Unbalanced JSON braces in LLM output")


def _validate_plan(parsed: Dict[str, Any]) -> None:
    if not isinstance(parsed, dict):
        raise ValueError("Top-level is not a JSON object")
    if "intents" not in parsed or not isinstance(parsed["intents"], list):
        raise ValueError("Missing or invalid `intents`")
    if "plan" not in parsed or not isinstance(parsed["plan"], list):
        raise ValueError("Missing or invalid `plan`")

    valid_skills = {s["name"] for s in SKILL_CATALOG}

    for i, intent in enumerate(parsed["intents"]):
        if not isinstance(intent, dict):
            raise ValueError(f"intents[{i}] not an object")
        if intent.get("type") not in INTENT_TYPES:
            raise ValueError(f"intents[{i}].type invalid: {intent.get('type')}")
        c = intent.get("confidence", 0)
        if not isinstance(c, (int, float)) or not (0.0 <= float(c) <= 1.0):
            raise ValueError(f"intents[{i}].confidence out of range: {c}")
        intent.setdefault("params", {})

    for i, step in enumerate(parsed["plan"]):
        if not isinstance(step, dict):
            raise ValueError(f"plan[{i}] not an object")
        if step.get("skill") not in valid_skills:
            raise ValueError(f"plan[{i}].skill not in catalog: {step.get('skill')}")
        if step["skill"] in ("email.commit_draft", "calendar.commit_event"):
            raise ValueError(f"plan must NEVER schedule {step['skill']} directly")
        if step["skill"] in ("email.stage_draft", "calendar.stage_event") and not step.get("needs_consent", False):
            # Auto-correct — AGENTS.md rule #1 is non-negotiable.
            step["needs_consent"] = True
        step.setdefault("params", {})
        step.setdefault("branch", f"intent#{i}:unknown")


# ---------------------------------------------------------------------------
# Deterministic local fallback
# ---------------------------------------------------------------------------

_KNOWN_PEOPLE = [
    "boss", "my boss", "Priya", "Priya Raman",
    "Acme Corp", "Acme", "Jane Doe", "Jane",
    "Marcus Shaw", "Marcus", "Shaw",
    "Eleanor Shaw", "Shaw Industrial",
]


def _next_weekday(today: date, target_weekday: int) -> date:
    days_ahead = (target_weekday - today.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    return today + timedelta(days=days_ahead)


_WEEKDAY_NAMES = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def _resolve_relative_date(text: str) -> Optional[str]:
    today = date.today()
    t = text.lower()
    if "tomorrow" in t:
        return (today + timedelta(days=1)).isoformat()
    for name, idx in _WEEKDAY_NAMES.items():
        if f"next {name}" in t or name in t:
            return _next_weekday(today, idx).isoformat()
    return None


def _extract_person_mention(q: str) -> str:
    for known in _KNOWN_PEOPLE:
        if known.lower() in q.lower():
            return known
    return q


def _extract_subject_hint(q: str) -> str:
    # Crude: take phrase after "about" or "saying" or "regarding"
    ql = q.lower()
    for marker in [" about ", " regarding ", " re ", " saying "]:
        if marker in ql:
            i = ql.index(marker) + len(marker)
            return q[i:].rstrip(".?!").strip()[:80]
    return "Re: your message"


def _local_fallback_plan(query: str) -> Dict[str, Any]:
    q = query.lower()
    intents: List[Dict[str, Any]] = []

    wants_summary = any(k in q for k in ["summarize", "summary", "unread", "what's in my inbox"])
    wants_draft = any(k in q for k in ["draft", "reply", "respond", "write back"])
    wants_event = any(k in q for k in ["calendar", "event", "schedule", "meeting", "follow-up call", "set up a call"])

    if wants_summary:
        intents.append({"type": "email_summarize_unread", "confidence": 0.9, "params": {}})
    if wants_draft:
        intents.append({"type": "email_draft_reply", "confidence": 0.85, "params": {}})
    if wants_event:
        intents.append({"type": "calendar_stage_event", "confidence": 0.85, "params": {}})
    if not intents:
        intents.append({"type": "unknown", "confidence": 0.3, "params": {}})

    person = _extract_person_mention(query)
    subject = _extract_subject_hint(query)
    rel_date = _resolve_relative_date(query) or date.today().isoformat()

    plan: List[Dict[str, Any]] = []
    for idx, intent in enumerate(intents):
        branch = f"intent#{idx}:{intent['type']}"
        t = intent["type"]
        if t == "email_summarize_unread":
            params: Dict[str, Any] = {}
            # Heuristic: "from my boss" → filter
            if "boss" in q or "priya" in q:
                params["from"] = "Priya"
            plan.append({
                "skill": "email.summarize",
                "params": params,
                "branch": branch,
                "needs_consent": False,
                "rationale": "fallback: summarize unread inbox (optionally filtered)",
            })
        elif t == "email_draft_reply":
            plan.append({
                "skill": "person.resolve",
                "params": {"mention": person},
                "branch": branch,
                "needs_consent": False,
                "then": {
                    "skill": "email.stage_draft",
                    "param_from_resolve": True,
                    "extra": {
                        "subject": subject if subject.lower().startswith("re:") else f"Re: {subject}",
                        "body": (
                            f"Hi,\n\nThanks for your note. {query.strip()}\n\n"
                            f"Best,\nAlex"
                        ),
                    },
                },
                "rationale": "fallback: resolve recipient then stage draft (consent required)",
            })
        elif t == "calendar_stage_event":
            start_iso = f"{rel_date}T10:00:00Z"
            end_iso = f"{rel_date}T10:30:00Z"
            plan.append({
                "skill": "person.resolve",
                "params": {"mention": person},
                "branch": branch,
                "needs_consent": False,
                "then": {
                    "skill": "calendar.stage_event",
                    "param_from_resolve": False,
                    "extra": {
                        "title": f"Follow-up with {person}",
                        "start": start_iso,
                        "end": end_iso,
                        "attendees": [],
                        "description": query.strip(),
                    },
                },
                "rationale": "fallback: resolve attendee then stage event (consent required)",
            })
        else:
            plan.append({
                "skill": "email.list_unread",
                "params": {"max_results": 5},
                "branch": branch,
                "needs_consent": False,
                "rationale": "fallback: unknown query — show unread inbox as a starting point",
            })

    return {"intents": intents, "plan": plan}
