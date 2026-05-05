"""MCP-style skill registry.

Phase 0: skills are local Python callables backed by fixtures.
Phase 1+: same registry interface, but skills will be MCP server proxies.

A skill is any callable matching:
    fn(params: dict, trace: "ExecutionTrace") -> dict

Registry is a process-global singleton keyed by skill name.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from harness import ExecutionTrace

SkillFn = Callable[[Dict[str, Any], "ExecutionTrace"], Dict[str, Any]]


@dataclass
class SkillSpec:
    name: str
    description: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    fn: SkillFn
    tags: List[str] = field(default_factory=list)


class MCPRegistry:
    def __init__(self) -> None:
        self._skills: Dict[str, SkillSpec] = {}

    def add_skill(self, spec: SkillSpec) -> None:
        if spec.name in self._skills:
            raise ValueError(f"Skill already registered: {spec.name}")
        self._skills[spec.name] = spec

    def get_skill(self, name: str) -> SkillSpec:
        if name not in self._skills:
            raise KeyError(f"Unknown skill: {name}. Registered: {list(self._skills)}")
        return self._skills[name]

    def list_skills(self, tag: Optional[str] = None) -> List[SkillSpec]:
        skills = list(self._skills.values())
        if tag:
            skills = [s for s in skills if tag in s.tags]
        return skills

    def invoke(
        self,
        name: str,
        params: Dict[str, Any],
        trace: "ExecutionTrace",
    ) -> Dict[str, Any]:
        """Invoke a skill with full trace instrumentation."""
        spec = self.get_skill(name)
        step_id = trace.start_step(
            kind="skill_call",
            label=f"skill:{name}",
            metadata={"params": params, "tags": spec.tags},
        )
        t0 = time.perf_counter()
        try:
            result = spec.fn(params, trace)
            latency_ms = (time.perf_counter() - t0) * 1000
            trace.end_step(step_id, status="ok", output=result, latency_ms=latency_ms)
            return result
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000
            trace.end_step(
                step_id,
                status="error",
                output={"error": str(e), "type": type(e).__name__},
                latency_ms=latency_ms,
            )
            raise


_REGISTRY: Optional[MCPRegistry] = None


def get_registry() -> MCPRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = MCPRegistry()
        _bootstrap_default_skills(_REGISTRY)
    return _REGISTRY


def _bootstrap_default_skills(reg: MCPRegistry) -> None:
    """Wire the Alex stub-backed skills into the registry."""
    from skills import fixtures

    # === ALEX UPDATE === Email + calendar surface replaces Kai customer skills.

    reg.add_skill(SkillSpec(
        name="person.resolve",
        description="Fuzzy-resolve a person mention (name/email/alias) to canonical record + confidence.",
        input_schema={"mention": "str"},
        output_schema={"candidates": "list", "best": "dict", "confidence": "float"},
        fn=fixtures.skill_person_resolve,
        tags=["read", "resolution"],
    ))
    reg.add_skill(SkillSpec(
        name="email.list_unread",
        description="List unread inbox emails. Default scope is unread-only (AGENTS.md rule #6).",
        input_schema={"max_results": "int", "from": "str (optional substring filter)"},
        output_schema={"emails": "list", "count": "int"},
        fn=fixtures.skill_email_list_unread,
        tags=["read", "email"],
    ))
    reg.add_skill(SkillSpec(
        name="email.get",
        description="Fetch the full body of one email by id.",
        input_schema={"email_id": "str"},
        output_schema={"email": "dict"},
        fn=fixtures.skill_email_get,
        tags=["read", "email"],
    ))
    reg.add_skill(SkillSpec(
        name="email.search",
        description="Search inbox by free-text query (Gmail operators supported: from:, subject:, etc).",
        input_schema={"query": "str", "max_results": "int (default 5)"},
        output_schema={"emails": "list", "count": "int"},
        fn=fixtures.skill_email_search,
        tags=["read", "email"],
    ))
    reg.add_skill(SkillSpec(
        name="email.summarize",
        description="Summarize a list of emails (or unread inbox if no list given).",
        input_schema={"emails": "list (optional)", "from": "str (optional)"},
        output_schema={"summary": "str", "bullets": "list", "count": "int"},
        fn=fixtures.skill_email_summarize,
        tags=["read", "email"],
    ))
    reg.add_skill(SkillSpec(
        name="email.stage_draft",
        description="Stage a reply/email. ALWAYS requires consent before commit (AGENTS.md rule #1).",
        input_schema={"to": "str", "subject": "str", "body": "str", "in_reply_to": "str (optional)"},
        output_schema={"staged_id": "str", "preview": "dict", "consent_prompt": "str"},
        fn=fixtures.skill_email_stage_draft,
        tags=["write", "staged", "email"],
    ))
    reg.add_skill(SkillSpec(
        name="email.commit_draft",
        description="Send a previously-staged draft. Requires staged_id + user consent token.",
        input_schema={"staged_id": "str", "consent_token": "str"},
        output_schema={"message_id": "str", "url": "str"},
        fn=fixtures.skill_email_commit_draft,
        tags=["write", "email"],
    ))
    reg.add_skill(SkillSpec(
        name="calendar.list_upcoming",
        description="List upcoming events for context.",
        input_schema={"days": "int"},
        output_schema={"events": "list"},
        fn=fixtures.skill_calendar_list_upcoming,
        tags=["read", "calendar"],
    ))
    reg.add_skill(SkillSpec(
        name="calendar.stage_event",
        description="Stage a calendar event. ALWAYS requires consent before commit.",
        input_schema={"title": "str", "start": "ISO datetime", "end": "ISO datetime",
                      "attendees": "list[str email]", "description": "str"},
        output_schema={"staged_id": "str", "preview": "dict", "consent_prompt": "str"},
        fn=fixtures.skill_calendar_stage_event,
        tags=["write", "staged", "calendar"],
    ))
    reg.add_skill(SkillSpec(
        name="calendar.commit_event",
        description="Commit a previously-staged event. Requires staged_id + consent.",
        input_schema={"staged_id": "str", "consent_token": "str"},
        output_schema={"event_id": "str", "url": "str"},
        fn=fixtures.skill_calendar_commit_event,
        tags=["write", "calendar"],
    ))
    reg.add_skill(SkillSpec(
        name="artifact.save",
        description="Persist surface data (cards, charts, staged tasks) to artifacts/<trace_id>/ as JSON + Markdown.",
        input_schema={"trace_id": "str", "surface": "dict"},
        output_schema={"artifact_path": "str", "url": "str", "files": "list"},
        fn=fixtures.skill_artifact_save,
        tags=["write", "artifact", "internal"],
    ))
    reg.add_skill(SkillSpec(
        name="trace.analyze",
        description="Read the last 3-5 traces and propose AGENTS.md rule additions or hook improvements.",
        input_schema={"limit": "int"},
        output_schema={"suggestions": "list", "new_rules": "list", "analyzed_count": "int"},
        fn=fixtures.skill_trace_analyze,
        tags=["read", "meta", "internal"],
    ))
    reg.add_skill(SkillSpec(
        name="evaluator.score_response",
        description="Score the rendered surface for completeness, structure, and consent compliance.",
        input_schema={"surface": "dict", "query": "str", "trace_summary": "dict"},
        output_schema={"score": "int", "feedback": "str", "rubric": "dict"},
        fn=fixtures.skill_evaluator_score_response,
        tags=["read", "meta", "evaluator", "internal"],
    ))
