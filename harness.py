"""Kai harness — Phase 0 orchestrator.

Mental model:
  * State        = filesystem (traces/, artifacts/) + git + AGENTS.md
  * Skills       = MCP-style registry (stubbed with fixtures here)
  * Loop         = ReAct (Reason → Act → Observe) wrapped in a Ralph
                   continuation that re-injects goal + AGENTS.md + latest
                   trace at every iteration until the goal is satisfied
                   or the user types "done".
  * Hooks        = pre/post around skill calls and surface emission
                   (consent staging, persona injection, trace render)
  * Trace-first  = every Observe writes to traces/<trace_id>.json BEFORE
                   the surface response is produced.

Phase 0 has no LLM — the "reasoner" is a small rule-based planner that
turns classified intents into a skill plan. The contract is the same
shape we'll feed an LLM in Phase 1, so the loop, hooks, and trace
plumbing stay identical.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.tree import Tree
    _RICH = True
except ImportError:  # rich is optional
    _RICH = False

from skills.mcp_registry import get_registry
from skills.llm_planner import generate_plan as llm_generate_plan


HERE = Path(__file__).parent
TRACES_DIR = HERE / "traces"
ARTIFACTS_DIR = HERE / "artifacts"
AGENTS_MD = HERE / "AGENTS.md"

TRACES_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

console = Console() if _RICH else None


# =============================================================================
# Execution Trace
# =============================================================================

@dataclass
class TraceStep:
    step_id: str
    parent_id: Optional[str]
    branch: Optional[str]            # parallel-branch label, e.g. "intent#0"
    kind: str                        # reason | skill_call | hook | observe | surface | consent
    label: str
    started_at: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    output: Any = None
    status: str = "pending"          # pending | ok | error | staged | confirmed | cancelled
    latency_ms: Optional[float] = None
    ended_at: Optional[float] = None


@dataclass
class ExecutionTrace:
    trace_id: str
    query: str
    persona: str
    started_at: float
    steps: List[TraceStep] = field(default_factory=list)
    branches: List[str] = field(default_factory=list)
    goal: str = ""
    agents_md_snapshot: str = ""
    finished_at: Optional[float] = None
    surface_summary: Dict[str, Any] = field(default_factory=dict)

    # ---- step lifecycle ---------------------------------------------------

    def start_step(
        self,
        kind: str,
        label: str,
        parent_id: Optional[str] = None,
        branch: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        step_id = f"s_{len(self.steps):03d}_{uuid.uuid4().hex[:6]}"
        self.steps.append(TraceStep(
            step_id=step_id,
            parent_id=parent_id,
            branch=branch,
            kind=kind,
            label=label,
            started_at=time.time(),
            metadata=metadata or {},
        ))
        return step_id

    def end_step(
        self,
        step_id: str,
        status: str,
        output: Any = None,
        latency_ms: Optional[float] = None,
    ) -> None:
        for s in self.steps:
            if s.step_id == step_id:
                s.status = status
                s.output = output
                s.latency_ms = latency_ms
                s.ended_at = time.time()
                return
        raise KeyError(f"Unknown step_id: {step_id}")

    def add_branch(self, branch: str) -> None:
        if branch not in self.branches:
            self.branches.append(branch)

    # ---- persistence ------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "query": self.query,
            "persona": self.persona,
            "goal": self.goal,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "branches": self.branches,
            "steps": [asdict(s) for s in self.steps],
            "surface_summary": self.surface_summary,
            "agents_md_snapshot": self.agents_md_snapshot,
        }

    def write(self) -> Path:
        path = TRACES_DIR / f"{self.trace_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path


# =============================================================================
# Hooks
# =============================================================================

HookFn = Callable[[Dict[str, Any], ExecutionTrace], Dict[str, Any]]


@dataclass
class HookRegistry:
    pre: Dict[str, List[HookFn]] = field(default_factory=dict)
    post: Dict[str, List[HookFn]] = field(default_factory=dict)

    def register_pre(self, event: str, fn: HookFn) -> None:
        self.pre.setdefault(event, []).append(fn)

    def register_post(self, event: str, fn: HookFn) -> None:
        self.post.setdefault(event, []).append(fn)

    def fire(self, phase: str, event: str, ctx: Dict[str, Any], trace: ExecutionTrace) -> Dict[str, Any]:
        bucket = (self.pre if phase == "pre" else self.post).get(event, [])
        for fn in bucket:
            sid = trace.start_step(
                kind="hook",
                label=f"{phase}:{event}:{fn.__name__}",
                metadata={"phase": phase, "event": event},
            )
            t0 = time.perf_counter()
            try:
                ctx = fn(ctx, trace) or ctx
                trace.end_step(sid, status="ok", latency_ms=(time.perf_counter() - t0) * 1000)
            except Exception as e:
                trace.end_step(
                    sid,
                    status="error",
                    output={"error": str(e)},
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
                raise
        return ctx


# ---- default hooks ---------------------------------------------------------

def hook_persona_inject(ctx: Dict[str, Any], trace: ExecutionTrace) -> Dict[str, Any]:
    """Stamp the persona into surface options so the renderer can adjust tone."""
    ctx.setdefault("surface_options", {})["persona"] = trace.persona
    return ctx


def hook_consent_stage(ctx: Dict[str, Any], trace: ExecutionTrace) -> Dict[str, Any]:
    """For any planned write skill, force it through stage_create + consent."""
    plan = ctx.get("plan", [])
    rewritten: List[Dict[str, Any]] = []
    for step in plan:
        skill_name = step["skill"]
        # Heuristic: if skill is tagged 'write' but not already 'staged', insert stage.
        spec = get_registry().get_skill(skill_name)
        if "write" in spec.tags and "staged" not in spec.tags and skill_name != "task.commit":
            rewritten.append({
                "skill": "task.stage_create",
                "params": step["params"],
                "branch": step.get("branch"),
                "needs_consent": True,
            })
        else:
            rewritten.append(step)
    ctx["plan"] = rewritten
    return ctx


def hook_trace_render(ctx: Dict[str, Any], trace: ExecutionTrace) -> Dict[str, Any]:
    """Append a compact human-readable trace summary to the surface."""
    surface = ctx.get("surface", {})
    surface.setdefault("trace_summary", _summarize_trace(trace))
    ctx["surface"] = surface
    return ctx


def hook_evaluator_score(ctx: Dict[str, Any], trace: ExecutionTrace) -> Dict[str, Any]:
    """Score the surface against a rubric and stamp the result on surface + trace."""
    surface = ctx.get("surface", {}) or {}
    try:
        result = get_registry().invoke(
            "evaluator.score_response",
            {
                "surface": surface,
                "query": surface.get("query", ""),
                "trace_summary": _summarize_trace(trace),
            },
            trace,
        )
        surface["evaluation"] = result
        ctx["surface"] = surface
    except Exception as e:
        surface["evaluation"] = {"score": None, "feedback": f"evaluator failed: {e}"}
        ctx["surface"] = surface
    return ctx


def hook_artifact_save(ctx: Dict[str, Any], trace: ExecutionTrace) -> Dict[str, Any]:
    """Persist the rendered surface to artifacts/<trace_id>/ via the artifact.save skill."""
    surface = ctx.get("surface", {}) or {}
    try:
        result = get_registry().invoke(
            "artifact.save",
            {"trace_id": trace.trace_id, "surface": surface},
            trace,
        )
        surface["artifact"] = result
        ctx["surface"] = surface
    except Exception as e:
        # Don't fail the whole turn if artifact persistence breaks.
        surface["artifact"] = {"error": str(e)}
        ctx["surface"] = surface
    return ctx


def _summarize_trace(trace: ExecutionTrace) -> Dict[str, Any]:
    return {
        "trace_id": trace.trace_id,
        "step_count": len(trace.steps),
        "branches": trace.branches,
        "total_latency_ms": round(
            sum(s.latency_ms or 0 for s in trace.steps), 1
        ),
        "skills_called": [s.label for s in trace.steps if s.kind == "skill_call"],
    }


# =============================================================================
# Planner (Phase 0 rule-based stand-in for the LLM reasoner)
# =============================================================================

def plan_from_intents(
    query: str,
    intents: List[Dict[str, Any]],
    trace: ExecutionTrace,
) -> List[Dict[str, Any]]:
    """Turn classified intents into a skill plan, one entry per branch."""
    plan: List[Dict[str, Any]] = []

    for idx, intent in enumerate(intents):
        branch = f"intent#{idx}:{intent['type']}"
        trace.add_branch(branch)

        if intent["type"] == "customer_360":
            plan.append({
                "skill": "entity.resolve",
                "params": {"mention": _extract_customer_mention(query), "entity_type": "customer"},
                "branch": branch,
                "then": {"skill": "customer.get_360", "param_from_resolve": True},
            })
        elif intent["type"] == "revenue_chart":
            plan.append({
                "skill": "entity.resolve",
                "params": {"mention": _extract_customer_mention(query), "entity_type": "customer"},
                "branch": branch,
                "then": {"skill": "analytics.revenue_series", "param_from_resolve": True, "extra": {"range": "6m"}},
            })
        elif intent["type"] == "task_create":
            plan.append({
                "skill": "task.stage_create",
                "params": {
                    "title": _extract_task_title(query),
                    "due_date": "2026-05-11",
                    "assignee": "self",
                    "context": {"source_query": query},
                },
                "branch": branch,
                "needs_consent": True,
            })
        elif intent["type"] == "ar_check":
            plan.append({
                "skill": "entity.resolve",
                "params": {"mention": _extract_customer_mention(query), "entity_type": "customer"},
                "branch": branch,
                "then": {"skill": "customer.get_360", "param_from_resolve": True, "project": ["ar_balance_usd", "ar_overdue_usd"]},
            })
        else:
            plan.append({
                "skill": "intent.classify",
                "params": {"query": query},
                "branch": branch,
                "note": "fallback — unknown intent",
            })

    return plan


def _extract_customer_mention(q: str) -> str:
    # Cheap heuristic: take the longest capitalized run, fall back to known names.
    for known in ["Shaw N Solutions", "Acme Corp", "Acme", "Shaw Industrial", "Shaw"]:
        if known.lower() in q.lower():
            return known
    return q


def _extract_task_title(q: str) -> str:
    q = q.strip()
    for prefix in ["create a task to ", "create task ", "remind me to ", "follow up on ", "schedule a call to "]:
        if prefix in q.lower():
            i = q.lower().index(prefix) + len(prefix)
            return q[i:].rstrip(".?! ")
    return q


# =============================================================================
# AGENTS.md loader
# =============================================================================

def load_agents_md() -> str:
    if not AGENTS_MD.exists():
        return ""
    return AGENTS_MD.read_text()


# =============================================================================
# Core: process_query — one ReAct turn
# =============================================================================

def process_query(
    query: str,
    persona: str = "Professional",
    hooks: Optional[HookRegistry] = None,
    auto_consent: bool = False,
) -> Dict[str, Any]:
    """Run a single ReAct turn end-to-end.

    Returns: {trace, surface, needs_consent, consent_prompts}
    """
    hooks = hooks or _default_hooks()
    registry = get_registry()

    trace = ExecutionTrace(
        trace_id=f"trc_{uuid.uuid4().hex[:10]}",
        query=query,
        persona=persona,
        started_at=time.time(),
        goal=query,
        agents_md_snapshot=load_agents_md(),
    )

    # ---- REASON + PLAN (LLM-powered, single shot) ------------------------
    # Phase 1: one Claude call replaces the Phase-0 classify+plan_from_intents
    # pair. The output schema is identical so downstream Act/Observe is
    # unchanged. On any failure the planner returns mode="fallback" with a
    # deterministic local plan, so the loop always proceeds.
    reason_id = trace.start_step(
        kind="reason",
        label="llm_planner.generate_plan",
        metadata={"persona": persona},
    )
    t0 = time.perf_counter()
    last_summary = getattr(process_query, "_last_trace_summary", None)
    planner_out = llm_generate_plan(
        query=query,
        persona=persona,
        agents_md=trace.agents_md_snapshot,
        last_trace_summary=last_summary,
    )
    intents = planner_out.get("intents", []) or []
    plan = planner_out.get("plan", []) or []
    for idx, branch in enumerate({s.get("branch", f"intent#{idx}") for idx, s in enumerate(plan)}):
        if branch:
            trace.add_branch(branch)
    trace.end_step(
        reason_id,
        status="ok" if planner_out.get("mode") == "llm" else "ok",
        output={
            "mode": planner_out.get("mode"),
            "model": planner_out.get("model"),
            "error": planner_out.get("error"),
            "intents": intents,
            "plan": plan,
            "notes": planner_out.get("notes"),
            "usage": planner_out.get("usage", {"input_tokens": 0, "output_tokens": 0}),
        },
        latency_ms=(time.perf_counter() - t0) * 1000,
    )

    # pre-hook: consent staging rewrites the plan
    ctx: Dict[str, Any] = {"plan": plan, "query": query}
    ctx = hooks.fire("pre", "act", ctx, trace)
    plan = ctx["plan"]

    # ---- ACT: execute branches in sequence (parallel-ready data shape) ---
    branch_results: Dict[str, Any] = {}
    consent_prompts: List[Dict[str, Any]] = []
    last_search_hits: List[Dict[str, Any]] = []

    for step in plan:
        branch = step.get("branch", "main")
        # Resolve search-result sentinels (e.g. "from_search_result_0") before exec.
        step = _resolve_search_sentinels(step, last_search_hits)
        result = _execute_plan_step(step, registry, trace)
        # Capture search hits so a later same-branch step can reference them.
        if isinstance(result, dict) and step.get("skill") == "email.search":
            last_search_hits = result.get("emails", []) or []
            # Preserve search result on its own branch key so it surfaces.
            existing = branch_results.get(branch)
            if existing is None:
                branch_results[branch] = result
            else:
                branch_results[branch] = {"search": result, **(existing if isinstance(existing, dict) else {})}
        else:
            branch_results[branch] = result

        # Surface any staged-task consent prompts.
        if isinstance(result, dict) and result.get("requires_consent"):
            consent_prompts.append({
                "branch": branch,
                "staged_id": result["staged_id"],
                "prompt": result["consent_prompt"],
                "preview": result["preview"],
            })

    # ---- OBSERVE / SURFACE -----------------------------------------------
    obs_id = trace.start_step(kind="observe", label="aggregate_results")
    surface = _build_surface(query, intents, branch_results)
    trace.end_step(obs_id, status="ok", output={"branches": list(branch_results.keys())})

    ctx = {"surface": surface, "trace": trace, "consent_prompts": consent_prompts}
    ctx = hooks.fire("post", "surface", ctx, trace)
    surface = ctx["surface"]

    # ---- AUTO-CONSENT (demo convenience) ---------------------------------
    if auto_consent and consent_prompts:
        for cp in consent_prompts:
            commit_id = trace.start_step(
                kind="consent",
                label=f"auto_confirm:{cp['staged_id']}",
                branch=cp["branch"],
            )
            commit_skill = _commit_skill_for(cp["staged_id"])
            committed = registry.invoke(
                commit_skill,
                {"staged_id": cp["staged_id"], "consent_token": "auto-demo"},
                trace,
            )
            trace.end_step(commit_id, status="confirmed", output=committed)
            branch_results[cp["branch"]] = {**branch_results[cp["branch"]], "committed": committed}
        consent_prompts = []
        surface = _build_surface(query, intents, branch_results)

    # ---- finalize --------------------------------------------------------
    trace.finished_at = time.time()
    trace.surface_summary = _summarize_trace(trace)
    # Stash for next-turn LLM planner context re-injection (Ralph rule).
    process_query._last_trace_summary = trace.surface_summary  # type: ignore[attr-defined]
    trace.write()

    return {
        "trace": trace,
        "surface": surface,
        "branch_results": branch_results,
        "needs_consent": bool(consent_prompts),
        "consent_prompts": consent_prompts,
    }


# === ALEX UPDATE === resolve "from_search_result_<i>" sentinels in plan params.
_SEARCH_SENTINEL_RE = __import__("re").compile(r"^from_search_result_(\d+)$")


def _resolve_search_sentinels(step: Dict[str, Any], hits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Replace `from_search_result_<i>` sentinels in step params with real fields.

    Field mapping for stage_draft:
        email_id   -> hits[i]["id"]
        thread_id  -> hits[i]["thread_id"]
        to         -> hits[i]["from"]
        subject    -> if value contains "<subject from search>", replace with hits[i]["subject"]
    """
    if not hits:
        return step
    params = dict(step.get("params") or {})
    for key in ("email_id", "thread_id", "to"):
        v = params.get(key)
        if not isinstance(v, str):
            continue
        m = _SEARCH_SENTINEL_RE.match(v)
        if not m:
            continue
        idx = int(m.group(1))
        if idx >= len(hits):
            continue
        hit = hits[idx]
        if key == "email_id":
            params[key] = hit.get("id", "")
        elif key == "thread_id":
            params[key] = hit.get("thread_id", "")
        elif key == "to":
            params[key] = hit.get("from", "")
    subj = params.get("subject")
    if isinstance(subj, str) and "<subject from search>" in subj and hits:
        params["subject"] = subj.replace("<subject from search>", hits[0].get("subject", ""))
    out = dict(step)
    out["params"] = params
    return out


# === ALEX UPDATE === route auto/manual consent to the right commit skill.
def _commit_skill_for(staged_id: str) -> str:
    if staged_id.startswith("DRF-"):
        return "email.commit_draft"
    if staged_id.startswith("EVT-STG-"):
        return "calendar.commit_event"
    raise ValueError(f"Cannot route commit for staged_id: {staged_id}")


def _execute_plan_step(
    step: Dict[str, Any],
    registry,
    trace: ExecutionTrace,
) -> Dict[str, Any]:
    """Execute a plan step, including a chained `then` skill if present."""
    primary = registry.invoke(step["skill"], step["params"], trace)

    chain = step.get("then")
    if not chain:
        return primary

    # === ALEX UPDATE === resolve gate covers person.resolve too.
    if step["skill"] in ("entity.resolve", "person.resolve"):
        confidence = primary.get("confidence", 0.0)
        if confidence < 0.9:
            return {
                "resolve": primary,
                "needs_clarification": True,
                "clarification_prompt": _clarification_prompt(primary),
            }

    chain_params: Dict[str, Any] = {}
    if chain.get("param_from_resolve"):
        best = primary.get("best") or {}
        # Kai shape: customer_id from id. Alex shape: `to` from email.
        if "email" in best:
            chain_params["to"] = best["email"]
        if "id" in best and chain["skill"] in ("customer.get_360", "analytics.revenue_series"):
            chain_params["customer_id"] = best["id"]
    chain_params.update(chain.get("extra", {}))

    chained = registry.invoke(chain["skill"], chain_params, trace)

    if "project" in chain:
        cust = chained.get("customer", {})
        chained = {"customer_id": cust.get("id"), **{k: cust.get(k) for k in chain["project"]}}

    return {"resolve": primary, "result": chained}


def _clarification_prompt(resolve: Dict[str, Any]) -> str:
    cands = resolve.get("candidates", [])[:3]
    if not cands:
        return "I couldn't find a matching customer. Can you clarify?"
    names = ", ".join(f"{c['name']} ({c['id']})" for c in cands)
    return f"Multiple matches with similar confidence. Did you mean: {names}?"


def _build_surface(query: str, intents: List[Dict[str, Any]], branch_results: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "query": query,
        "intents": intents,
        "is_multi_intent": len(intents) > 1,
        "branches": branch_results,
    }


# =============================================================================
# Ralph loop — re-injects goal + AGENTS.md + latest trace each iteration
# =============================================================================

def ralph_loop(
    initial_query: Optional[str] = None,
    persona: str = "Professional",
    auto_consent: bool = True,
    max_iterations: int = 50,
) -> None:
    """Interactive Ralph continuation. Type 'done' to exit."""
    hooks = _default_hooks()
    iteration = 0
    pending_consents: List[Dict[str, Any]] = []
    last_trace: Optional[ExecutionTrace] = None

    queue: List[str] = [initial_query] if initial_query else []

    # === ALEX UPDATE === banner
    _print(f"[bold cyan]Alex ready.[/bold cyan] Persona = {persona}. Type 'done' to exit.\n")
    _print(f"[dim]AGENTS.md loaded ({len(load_agents_md())} chars). traces/ → {TRACES_DIR}[/dim]\n")

    while iteration < max_iterations:
        iteration += 1

        # Re-inject context (goal + rules + latest trace summary).
        _print(f"[bold]── Iteration {iteration} ──[/bold]")
        if last_trace:
            _print(f"[dim]Re-injecting: goal='{last_trace.goal}' • last_trace={last_trace.trace_id} "
                   f"• steps={len(last_trace.steps)}[/dim]")

        if pending_consents:
            for cp in pending_consents:
                _print(f"[yellow]CONSENT REQUIRED[/yellow] ({cp['branch']}): {cp['prompt']}")
            ans = _prompt("confirm/cancel/skip > ").strip().lower()
            if ans in ("confirm", "y", "yes"):
                _confirm_consents(pending_consents)
            elif ans in ("cancel", "n", "no"):
                _cancel_consents(pending_consents)
            pending_consents = []
            continue

        if queue:
            query = queue.pop(0)
            _print(f"[green]>[/green] {query}")
        else:
            query = _prompt("kai> ").strip()

        if not query:
            continue
        if query.lower() in ("done", "exit", "quit"):
            _print("[bold cyan]Goal complete. Exiting Ralph loop.[/bold cyan]")
            return

        result = process_query(query, persona=persona, hooks=hooks, auto_consent=auto_consent)
        last_trace = result["trace"]

        _render_surface(result)

        if result["needs_consent"] and not auto_consent:
            pending_consents = result["consent_prompts"]

        # Self-improvement cadence: every 5 iterations, run trace.analyze and
        # surface suggestions. AGENTS.md rule #10.
        if iteration % 5 == 0:
            _run_periodic_trace_analysis(iteration)

    _print(f"[red]Hit max_iterations={max_iterations}. Stopping.[/red]")


def _run_periodic_trace_analysis(iteration: int) -> None:
    """Invoke the trace.analyze meta-skill and pretty-print its proposals."""
    reg = get_registry()
    meta = ExecutionTrace(
        trace_id=f"meta_{uuid.uuid4().hex[:10]}",
        query="<trace.analyze>",
        persona="MetaHarness",
        started_at=time.time(),
        goal="self-improvement: analyze recent traces and propose AGENTS.md edits",
        agents_md_snapshot=load_agents_md(),
    )
    try:
        result = reg.invoke("trace.analyze", {"limit": 5}, meta)
    except Exception as e:
        _print(f"[red]trace.analyze failed: {e}[/red]")
        meta.finished_at = time.time()
        meta.write()
        return

    meta.finished_at = time.time()
    meta.write()

    _render_self_improvement(iteration, result)


def _render_self_improvement(iteration: int, result: Dict[str, Any]) -> None:
    suggestions = result.get("suggestions", []) or []
    new_rules = result.get("new_rules", []) or []
    n = result.get("analyzed_count", 0)

    if not console:
        print(f"\n[self-improve · iter {iteration}] analyzed={n} "
              f"suggestions={len(suggestions)} new_rules={len(new_rules)}")
        for s in suggestions:
            print(f"  · [{s.get('kind','?')}] {s.get('message','')}")
        for r in new_rules:
            print(f"  ✚ proposed rule: {r.get('text','')}")
        print()
        return

    if not suggestions and not new_rules:
        console.print(Panel(
            f"[dim]No actionable patterns yet. Analyzed {n} trace(s).[/dim]",
            title=f"[bold]🪞 Self-Improvement · iter {iteration}[/bold]",
            border_style="dim",
        ))
        return

    tbl = Table(box=None, show_header=True, header_style="bold dim", expand=True)
    tbl.add_column("kind", style="bold cyan", no_wrap=True)
    tbl.add_column("suggestion", overflow="fold")
    kind_emoji = {
        "performance": "⚡", "reliability": "🛡", "ux": "🎯",
        "workflow": "🔁", "instrumentation": "🛰", "product": "📊",
    }
    for s in suggestions:
        emoji = kind_emoji.get(s.get("kind", ""), "•")
        tbl.add_row(f"{emoji} {s.get('kind','?')}", s.get("message", ""))

    rules_block = ""
    if new_rules:
        rules_lines = ["[bold yellow]✚ Proposed AGENTS.md additions:[/bold yellow]"]
        for r in new_rules:
            rules_lines.append(f"  [bold]·[/bold] {r.get('text','')}")
            if r.get("rationale"):
                rules_lines.append(f"    [dim italic]rationale: {r['rationale']}[/dim italic]")
        rules_block = "\n".join(rules_lines)

    from rich.console import Group
    body_parts: List[Any] = [tbl]
    if rules_block:
        body_parts.append(rules_block)

    console.print(Panel(
        Group(*body_parts),
        title=f"[bold magenta]🪞 Self-Improvement · iter {iteration} · "
              f"analyzed {n} trace(s)[/bold magenta]",
        border_style="magenta",
        padding=(1, 2),
    ))


def _confirm_consents(prompts: List[Dict[str, Any]]) -> None:
    reg = get_registry()
    # We need a trace to record this; create a tiny one.
    trace = ExecutionTrace(
        trace_id=f"trc_{uuid.uuid4().hex[:10]}",
        query="<consent batch>",
        persona="Professional",
        started_at=time.time(),
    )
    for cp in prompts:
        sid = trace.start_step(kind="consent", label=f"confirm:{cp['staged_id']}", branch=cp["branch"])
        commit_skill = _commit_skill_for(cp["staged_id"])
        out = reg.invoke(commit_skill, {"staged_id": cp["staged_id"], "consent_token": "user"}, trace)
        trace.end_step(sid, status="confirmed", output=out)
        ident = out.get("message_id") or out.get("event_id") or out.get("task_id") or "—"
        _print(f"[green]✓ Committed[/green] {ident} → {out.get('url','')}")
    trace.finished_at = time.time()
    trace.write()


def _cancel_consents(prompts: List[Dict[str, Any]]) -> None:
    for cp in prompts:
        _print(f"[red]✗ Cancelled[/red] staged {cp['staged_id']} ({cp['branch']})")


# =============================================================================
# Default hook wiring
# =============================================================================

def _default_hooks() -> HookRegistry:
    h = HookRegistry()
    h.register_pre("act", hook_consent_stage)
    h.register_post("surface", hook_persona_inject)
    h.register_post("surface", hook_trace_render)
    h.register_post("surface", hook_evaluator_score)
    h.register_post("surface", hook_artifact_save)
    return h


# =============================================================================
# Pretty printing
# =============================================================================

def _print(msg: str) -> None:
    if console:
        console.print(msg)
    else:
        # strip rich markup
        import re
        print(re.sub(r"\[/?[^\]]+\]", "", msg))


def _prompt(label: str) -> str:
    try:
        return input(label)
    except EOFError:
        return "done"


# ---- vision-grade rendering helpers ---------------------------------------

_BRANCH_PALETTE = ["cyan", "magenta", "green", "yellow", "blue", "red"]
_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


def _branch_color(idx: int) -> str:
    return _BRANCH_PALETTE[idx % len(_BRANCH_PALETTE)]


def _sparkline(values: List[float]) -> str:
    if not values:
        return ""
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    out = []
    for v in values:
        bucket = int(((v - lo) / span) * (len(_SPARK_BLOCKS) - 1))
        out.append(_SPARK_BLOCKS[bucket])
    return "".join(out)


def _money(n: float) -> str:
    try:
        return f"${n:,.0f}"
    except Exception:
        return str(n)


def _health_bar(score: int) -> str:
    filled = int((score / 100) * 20)
    bar = "█" * filled + "░" * (20 - filled)
    color = "green" if score >= 75 else "yellow" if score >= 50 else "red"
    return f"[{color}]{bar}[/{color}] [bold]{score}/100[/bold]"


def _intent_to_emoji(t: str) -> str:
    return {
        "customer_360": "👤",
        "revenue_chart": "📈",
        "task_create": "✅",
        "ar_check": "💰",
        "unknown": "❓",
    }.get(t, "•")


def _planner_chip(trace: "ExecutionTrace") -> str:
    """Find the planner step in the trace and return a colored mode chip."""
    for s in trace.steps:
        if s.label == "llm_planner.generate_plan":
            out = s.output or {}
            mode = out.get("mode", "?")
            model = out.get("model") or ""
            if mode == "llm":
                return f"[bold green]🧠 LLM[/bold green] [dim]{model}[/dim]"
            err = out.get("error", "")
            return f"[bold yellow]🛟 fallback[/bold yellow] [dim]{err[:60]}[/dim]"
    return "[dim]planner: ?[/dim]"


def _render_header_panel(surface: Dict[str, Any], trace: "ExecutionTrace") -> None:
    intent_chips = "  ".join(
        f"[bold]{_intent_to_emoji(i['type'])} {i['type']}[/bold] "
        f"[dim]({i['confidence']:.0%})[/dim]"
        for i in surface["intents"]
    )
    multi = "[bold yellow]⇉ multi-intent[/bold yellow]" if surface["is_multi_intent"] else "[dim]single intent[/dim]"
    planner_chip = _planner_chip(trace)
    body = (
        f"[bold white]❯[/bold white] [italic]{surface['query']}[/italic]\n\n"
        f"{intent_chips}\n\n"
        f"{multi}   {planner_chip}   [dim]· persona={trace.persona} · trace={trace.trace_id}[/dim]"
    )
    console.print(Panel(
        body,
        title="[bold cyan]Kai · Surface[/bold cyan]",
        border_style="cyan",
        padding=(1, 2),
    ))


def _render_customer_360(branch: str, color: str, customer: Dict[str, Any]) -> None:
    from rich.columns import Columns

    name = customer.get("name", "—")
    cid = customer.get("id", "—")
    tier = customer.get("tier", "—")
    industry = customer.get("industry", "—")
    contact = customer.get("primary_contact", {}) or {}
    health = customer.get("health_score", 0)
    ar = customer.get("ar_balance_usd", 0)
    overdue = customer.get("ar_overdue_usd", 0)
    ltv = customer.get("lifetime_value_usd", 0)
    open_tasks = customer.get("open_tasks", 0)

    # --- profile / contact column
    profile = (
        f"[bold white]{name}[/bold white]   [dim]{cid}[/dim]\n"
        f"[dim]Tier[/dim]      [bold]{tier}[/bold]\n"
        f"[dim]Industry[/dim]  {industry}\n"
        f"[dim]Last seen[/dim] {customer.get('last_interaction','—')}\n"
        f"[dim]Open tasks[/dim] {open_tasks}\n\n"
        f"[bold]Primary contact[/bold]\n"
        f"  {contact.get('name','—')}  [dim]· {contact.get('title','—')}[/dim]\n"
        f"  ✉  {contact.get('email','—')}\n"
        f"  ☎  {contact.get('phone','—')}"
    )

    # --- health / financial column
    overdue_color = "red" if overdue > 0 else "green"
    financial = (
        f"[bold]Health[/bold]\n  {_health_bar(int(health))}\n\n"
        f"[bold]AR Balance[/bold]   {_money(ar)}\n"
        f"[bold]Overdue[/bold]      [{overdue_color}]{_money(overdue)}[/{overdue_color}]\n"
        f"[bold]Lifetime Value[/bold] [green]{_money(ltv)}[/green]"
    )

    notes = customer.get("notes")
    notes_block = f"\n\n[italic dim]📝 {notes}[/italic dim]" if notes else ""

    profile_panel = Panel(profile, border_style=color, title="profile", padding=(1, 2))
    finance_panel = Panel(financial, border_style=color, title="health · financial", padding=(1, 2))
    cols = Columns([profile_panel, finance_panel], equal=True, expand=True)

    # --- recent orders table
    orders = customer.get("recent_orders") or []
    if orders:
        otbl = Table(box=None, pad_edge=False, show_header=True, header_style="bold dim")
        otbl.add_column("Order", style="bold")
        otbl.add_column("Date", style="dim")
        otbl.add_column("Amount", justify="right")
        otbl.add_column("Status")
        for o in orders:
            status = o.get("status", "—")
            status_color = {
                "Paid": "green", "Shipped": "cyan", "Invoiced": "blue",
                "Pending": "yellow", "Disputed": "red",
            }.get(status, "white")
            otbl.add_row(
                o.get("id", "—"),
                o.get("date", "—"),
                _money(o.get("amount_usd", 0)),
                f"[{status_color}]{status}[/{status_color}]",
            )
        orders_panel = Panel(otbl, border_style=color, title="recent orders", padding=(0, 1))
    else:
        orders_panel = Panel("[dim]No recent orders[/dim]", border_style=color, title="recent orders")

    container = Panel(
        _stack(cols, orders_panel, notes_block),
        title=f"[bold {color}]👤 Customer 360 · {branch}[/bold {color}]",
        border_style=color,
        padding=(1, 1),
    )
    console.print(container)


def _stack(*items) -> Any:
    from rich.console import Group
    parts = []
    for it in items:
        if it is None or it == "":
            continue
        parts.append(it)
    return Group(*parts)


def _render_revenue_chart(branch: str, color: str, payload: Dict[str, Any]) -> None:
    series = payload.get("series", []) or []
    summary = payload.get("summary", {}) or {}
    cust_id = payload.get("customer_id", "—")
    rng = payload.get("range", "—")

    if not series:
        console.print(Panel(
            "[dim]No revenue series available.[/dim]",
            title=f"[bold {color}]📈 Revenue · {branch}[/bold {color}]",
            border_style=color,
        ))
        return

    values = [float(p["revenue_usd"]) for p in series]
    spark = _sparkline(values)
    trend = summary.get("trend", "flat")
    trend_arrow = {"up": "▲", "down": "▼", "flat": "▶"}.get(trend, "·")
    trend_color = {"up": "green", "down": "red", "flat": "yellow"}.get(trend, "white")
    yoy = summary.get("yoy_pct", 0.0)
    mom = summary.get("mom_pct", 0.0)

    header = (
        f"[dim]customer[/dim] [bold]{cust_id}[/bold]   "
        f"[dim]range[/dim] {rng}   "
        f"[{trend_color}]{trend_arrow} {trend.upper()}[/{trend_color}]   "
        f"[dim]YoY[/dim] [{trend_color}]{yoy:+.1f}%[/{trend_color}]   "
        f"[dim]MoM[/dim] [{trend_color}]{mom:+.1f}%[/{trend_color}]\n\n"
        f"[bold {color}]{spark}[/bold {color}]   "
        f"[dim]min[/dim] {_money(min(values))}  [dim]max[/dim] {_money(max(values))}"
    )

    tbl = Table(box=None, pad_edge=False, show_header=True, header_style="bold dim")
    tbl.add_column("Month", style="dim")
    tbl.add_column("Revenue", justify="right", style="bold")
    tbl.add_column("Bar")
    hi = max(values)
    for p, v in zip(series, values):
        bar_len = int((v / hi) * 30)
        tbl.add_row(p["month"], _money(v), f"[{color}]{'█' * bar_len}[/{color}]")

    console.print(Panel(
        _stack(header, "", tbl),
        title=f"[bold {color}]📈 Revenue Chart · {branch}[/bold {color}]",
        border_style=color,
        padding=(1, 2),
    ))


def _render_staged_task(branch: str, color: str, staged: Dict[str, Any]) -> None:
    preview = staged.get("preview", {}) or {}
    staged_id = staged.get("staged_id", "—")
    committed = staged.get("committed")

    body_lines = [
        f"[bold white]Title[/bold white]      {preview.get('title','—')}",
        f"[bold white]Due[/bold white]        {preview.get('due_date','—')}",
        f"[bold white]Assignee[/bold white]   {preview.get('assignee','—')}",
    ]
    ctx = preview.get("context") or {}
    if ctx:
        body_lines.append(f"[dim]Context[/dim]    {json.dumps(ctx)[:120]}")
    body_lines.append(f"[dim]staged_id[/dim]  {staged_id}")

    if committed:
        body_lines.append("")
        body_lines.append(
            f"[bold green]✓ COMMITTED[/bold green]  {committed.get('task_id','')}  "
            f"[dim]{committed.get('url','')}[/dim]"
        )
        title_prefix = "✅ Task Confirmed"
        border = "green"
    else:
        body_lines.append("")
        body_lines.append(
            "[bold green][ Confirm ][/bold green]   "
            "[bold yellow][ Edit ][/bold yellow]   "
            "[bold red][ Cancel ][/bold red]"
        )
        body_lines.append(f"[dim italic]{staged.get('consent_prompt','Awaiting consent…')}[/dim italic]")
        title_prefix = "⏸  Task Staged · awaiting consent"
        border = "yellow"

    console.print(Panel(
        "\n".join(body_lines),
        title=f"[bold {border}]{title_prefix} · {branch}[/bold {border}]",
        border_style=border,
        padding=(1, 2),
    ))


def _render_clarification(branch: str, color: str, payload: Dict[str, Any]) -> None:
    resolve = payload.get("resolve", {}) or {}
    cands = resolve.get("candidates", []) or []
    prompt = payload.get("clarification_prompt", "Please clarify.")
    tbl = Table(box=None, show_header=True, header_style="bold dim")
    tbl.add_column("Candidate", style="bold")
    tbl.add_column("ID", style="dim")
    tbl.add_column("Score", justify="right")
    for c in cands[:5]:
        tbl.add_row(c.get("name", "—"), c.get("id", "—"), f"{c.get('score',0):.2f}")
    console.print(Panel(
        _stack(f"[bold yellow]🤔 {prompt}[/bold yellow]", "", tbl),
        title=f"[bold yellow]Clarification needed · {branch}[/bold yellow]",
        border_style="yellow",
        padding=(1, 2),
    ))


# === ALEX UPDATE === email draft + calendar event renderers
def _render_staged_draft(branch: str, color: str, staged: Dict[str, Any]) -> None:
    preview = staged.get("preview", {}) or {}
    staged_id = staged.get("staged_id", "—")
    committed = staged.get("committed")

    body_text = preview.get("body", "")
    if len(body_text) > 600:
        body_text = body_text[:600].rstrip() + "…"

    lines = [
        f"[bold white]To[/bold white]         {preview.get('to','—')}",
        f"[bold white]Subject[/bold white]    {preview.get('subject','—')}",
    ]
    if preview.get("in_reply_to"):
        lines.append(f"[dim]In-reply-to[/dim] {preview['in_reply_to']}")
    if preview.get("original_from") or preview.get("original_subject"):
        lines.append("")
        lines.append("[bold dim]──── replying to ────[/bold dim]")
        if preview.get("original_from"):
            lines.append(f"[dim]from[/dim]    {preview['original_from']}")
        if preview.get("original_subject"):
            lines.append(f"[dim]subject[/dim] {preview['original_subject']}")
        if preview.get("original_snippet"):
            snip = preview['original_snippet']
            if len(snip) > 200:
                snip = snip[:200].rstrip() + "…"
            lines.append(f"[italic dim]{snip}[/italic dim]")
    lines.append(f"[dim]staged_id[/dim]  {staged_id}")
    lines.append("")
    lines.append("[bold dim]──── body ────[/bold dim]")
    lines.append(body_text or "[dim italic](empty)[/dim italic]")

    if committed:
        lines.append("")
        lines.append(
            f"[bold green]✓ SENT[/bold green]  {committed.get('message_id','')}  "
            f"[dim]{committed.get('url','')}[/dim]"
        )
        title_prefix = "✉️  Email Sent"
        border = "green"
    else:
        lines.append("")
        lines.append(
            "[bold green][ Confirm send ][/bold green]   "
            "[bold yellow][ Edit ][/bold yellow]   "
            "[bold red][ Cancel ][/bold red]"
        )
        lines.append(f"[dim italic]{staged.get('consent_prompt','Awaiting consent…')}[/dim italic]")
        title_prefix = "⏸  Draft Staged · awaiting consent"
        border = "yellow"

    console.print(Panel(
        "\n".join(lines),
        title=f"[bold {border}]{title_prefix} · {branch}[/bold {border}]",
        border_style=border,
        padding=(1, 2),
    ))


def _render_staged_event(branch: str, color: str, staged: Dict[str, Any]) -> None:
    preview = staged.get("preview", {}) or {}
    staged_id = staged.get("staged_id", "—")
    committed = staged.get("committed")

    attendees = preview.get("attendees") or []
    attendees_str = ", ".join(attendees) if attendees else "[dim](none)[/dim]"
    description = preview.get("description") or ""
    if len(description) > 300:
        description = description[:300].rstrip() + "…"

    lines = [
        f"[bold white]Title[/bold white]       {preview.get('title','—')}",
        f"[bold white]Start[/bold white]       {preview.get('start','—')}",
        f"[bold white]End[/bold white]         {preview.get('end','—')}",
        f"[bold white]Attendees[/bold white]   {attendees_str}",
        f"[dim]staged_id[/dim]   {staged_id}",
    ]
    if description:
        lines.append("")
        lines.append(f"[dim italic]{description}[/dim italic]")

    if committed:
        lines.append("")
        lines.append(
            f"[bold green]✓ EVENT CREATED[/bold green]  {committed.get('event_id','')}  "
            f"[dim]{committed.get('url','')}[/dim]"
        )
        title_prefix = "📅 Event Created"
        border = "green"
    else:
        lines.append("")
        lines.append(
            "[bold green][ Confirm ][/bold green]   "
            "[bold yellow][ Edit ][/bold yellow]   "
            "[bold red][ Cancel ][/bold red]"
        )
        lines.append(f"[dim italic]{staged.get('consent_prompt','Awaiting consent…')}[/dim italic]")
        title_prefix = "⏸  Event Staged · awaiting consent"
        border = "yellow"

    console.print(Panel(
        "\n".join(lines),
        title=f"[bold {border}]{title_prefix} · {branch}[/bold {border}]",
        border_style=border,
        padding=(1, 2),
    ))


def _staged_kind(data: Dict[str, Any]) -> str:
    """Classify a staged/committed payload as 'draft' | 'event' | 'task'."""
    sid = data.get("staged_id") or ""
    if sid.startswith("DRF-"):
        return "draft"
    if sid.startswith("EVT-STG-"):
        return "event"
    preview = data.get("preview") or {}
    if "subject" in preview or "to" in preview:
        return "draft"
    if "start" in preview or "attendees" in preview:
        return "event"
    committed = data.get("committed") or {}
    if "message_id" in committed:
        return "draft"
    if "event_id" in committed:
        return "event"
    return "task"


def _render_branch(idx: int, branch: str, data: Any) -> None:
    color = _branch_color(idx)

    if not isinstance(data, dict):
        console.print(Panel(str(data), title=f"branch · {branch}", border_style=color))
        return

    # Clarification gate
    if data.get("needs_clarification"):
        _render_clarification(branch, color, data)
        return

    # Staged shapes (draft / event / task) — dispatch by preview/staged_id shape.
    if "staged_id" in data or data.get("committed") or data.get("requires_consent"):
        kind = _staged_kind(data)
        if kind == "draft":
            _render_staged_draft(branch, color, data)
        elif kind == "event":
            _render_staged_event(branch, color, data)
        else:
            _render_staged_task(branch, color, data)
        return

    # Chained shape: {"resolve": ..., "result": ...}
    if "result" in data:
        inner = data["result"]
        if isinstance(inner, dict) and "customer" in inner:
            _render_customer_360(branch, color, inner["customer"])
            return
        if isinstance(inner, dict) and "series" in inner:
            _render_revenue_chart(branch, color, inner)
            return
        # Projected AR-only shape
        if isinstance(inner, dict) and "ar_balance_usd" in inner:
            ar = inner.get("ar_balance_usd", 0)
            overdue = inner.get("ar_overdue_usd", 0)
            color_ov = "red" if overdue > 0 else "green"
            console.print(Panel(
                f"[dim]customer[/dim] [bold]{inner.get('customer_id','—')}[/bold]\n\n"
                f"[bold]AR Balance[/bold]  {_money(ar)}\n"
                f"[bold]Overdue[/bold]     [{color_ov}]{_money(overdue)}[/{color_ov}]",
                title=f"[bold {color}]💰 AR Snapshot · {branch}[/bold {color}]",
                border_style=color,
                padding=(1, 2),
            ))
            return

    # Direct customer shape (rare)
    if "customer" in data:
        _render_customer_360(branch, color, data["customer"])
        return

    # Fallback — pretty JSON
    console.print(Panel(
        json.dumps(data, indent=2, default=str)[:1500],
        title=f"branch · {branch}",
        border_style=color,
    ))


def _render_trace_table(trace: "ExecutionTrace") -> None:
    tbl = Table(
        title=f"[bold]🛰  Execution Trace · {trace.trace_id}[/bold]",
        title_style="bold white",
        header_style="bold dim",
        show_lines=False,
        expand=True,
    )
    tbl.add_column("step", style="dim", no_wrap=True)
    tbl.add_column("kind")
    tbl.add_column("label", overflow="fold")
    tbl.add_column("branch", style="magenta", overflow="fold")
    tbl.add_column("status")
    tbl.add_column("ms", justify="right")
    status_colors = {
        "ok": "green", "error": "red", "pending": "yellow",
        "staged": "yellow", "confirmed": "green", "cancelled": "red",
    }
    kind_colors = {
        "reason": "cyan", "skill_call": "blue", "hook": "magenta",
        "observe": "green", "surface": "white", "consent": "yellow",
    }
    for s in trace.steps:
        kc = kind_colors.get(s.kind, "white")
        sc = status_colors.get(s.status, "white")
        tbl.add_row(
            s.step_id,
            f"[{kc}]{s.kind}[/{kc}]",
            s.label,
            s.branch or "",
            f"[{sc}]{s.status}[/{sc}]",
            f"{s.latency_ms:.1f}" if s.latency_ms else "",
        )
    total_ms = sum(s.latency_ms or 0 for s in trace.steps)
    tbl.caption = (
        f"[dim]{len(trace.steps)} steps · "
        f"{len(trace.branches)} branch(es) · "
        f"total {total_ms:.1f}ms[/dim]"
    )
    console.print(tbl)


def _render_artifact_footer(surface: Dict[str, Any], trace: "ExecutionTrace") -> None:
    artifact = (surface or {}).get("artifact")
    if not artifact:
        return
    console.print(
        f"[dim]💾 Artifact saved → "
        f"[link={artifact.get('url','')}]{artifact.get('artifact_path','')}[/link][/dim]"
    )


def _render_evaluator_panel(surface: Dict[str, Any]) -> None:
    ev = (surface or {}).get("evaluation")
    if not ev:
        return
    score = ev.get("score")
    if score is None:
        console.print(f"[red]⚠  Evaluator: {ev.get('feedback','no score')}[/red]")
        return
    color = "green" if score >= 90 else "yellow" if score >= 70 else "red"
    bar_width = 30
    filled = int((score / 100) * bar_width)
    bar = f"[{color}]{'█' * filled}{'░' * (bar_width - filled)}[/{color}]"
    rubric = ev.get("rubric", {}) or {}
    rubric_chips = "  ".join(
        f"[{'green' if v.get('ok') else 'red'}]"
        f"{'✓' if v.get('ok') else '✗'} {k}[/{'green' if v.get('ok') else 'red'}]"
        for k, v in rubric.items()
    )
    body = (
        f"{bar}  [bold {color}]{score}/100[/bold {color}]\n\n"
        f"{rubric_chips}\n\n"
        f"[dim italic]{ev.get('feedback','')}[/dim italic]"
    )
    console.print(Panel(
        body,
        title="[bold]🎯 Response Evaluator[/bold]",
        border_style=color,
        padding=(1, 2),
    ))


def _render_surface(result: Dict[str, Any]) -> None:
    surface = result["surface"]
    trace: ExecutionTrace = result["trace"]

    if not console:
        print(json.dumps(surface, indent=2, default=str))
        print(f"\n[trace {trace.trace_id}] steps={len(trace.steps)} branches={trace.branches}")
        print(f"trace written → {TRACES_DIR / (trace.trace_id + '.json')}\n")
        return

    console.rule(style="dim cyan")
    _render_header_panel(surface, trace)

    branches = list(surface.get("branches", {}).items())
    if not branches:
        console.print("[dim]No branches produced.[/dim]")
    for idx, (branch, data) in enumerate(branches):
        _render_branch(idx, branch, data)

    _render_trace_table(trace)
    _render_evaluator_panel(surface)
    _render_artifact_footer(surface, trace)
    console.print(f"[dim]📁 Trace JSON → {TRACES_DIR / (trace.trace_id + '.json')}[/dim]")
    console.rule(style="dim cyan")
    console.print()


# =============================================================================
# Entry point
# =============================================================================

TOKEN_LOG_PATH = HERE / "traces" / "token_usage.log"


def _extract_trace_usage(trace: ExecutionTrace) -> Dict[str, int]:
    """Sum input/output tokens across all LLM-bearing steps in a trace."""
    totals = {"input_tokens": 0, "output_tokens": 0}
    for s in trace.steps:
        out = s.output if isinstance(s.output, dict) else None
        if not out:
            continue
        usage = out.get("usage")
        if isinstance(usage, dict):
            totals["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
            totals["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
    return totals


def _log_task_tokens(idx: int, query: str, trace_id: str, usage: Dict[str, int]) -> None:
    line = (
        f"[task {idx}] trace={trace_id} "
        f"in={usage['input_tokens']} out={usage['output_tokens']} "
        f"total={usage['input_tokens'] + usage['output_tokens']} "
        f"query={query!r}"
    )
    _print(f"[dim cyan]🔢 {line}[/dim cyan]")
    with TOKEN_LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _demo_mode() -> None:
    """Non-interactive sweep of the demo queries — useful for first run."""
    from skills.fixtures import DEMO_QUERIES
    hooks = _default_hooks()

    run_header = (
        f"\n=== demo run @ {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"({len(DEMO_QUERIES)} tasks) ===\n"
    )
    with TOKEN_LOG_PATH.open("a") as f:
        f.write(run_header)

    grand_in = 0
    grand_out = 0

    for i, q in enumerate(DEMO_QUERIES, 1):
        _print(f"\n[bold cyan]══ DEMO {i}/{len(DEMO_QUERIES)} ══[/bold cyan] {q}")
        result = process_query(q, persona="Professional", hooks=hooks, auto_consent=True)
        _render_surface(result)

        usage = _extract_trace_usage(result["trace"])
        grand_in += usage["input_tokens"]
        grand_out += usage["output_tokens"]
        _log_task_tokens(i, q, result["trace"].trace_id, usage)

    # End-of-demo: run the meta-skill so the user sees self-improvement output.
    _run_periodic_trace_analysis(iteration=len(DEMO_QUERIES))

    summary = (
        f"=== TOTAL · tasks={len(DEMO_QUERIES)} "
        f"input_tokens={grand_in} output_tokens={grand_out} "
        f"total_tokens={grand_in + grand_out} ===\n"
    )
    with TOKEN_LOG_PATH.open("a") as f:
        f.write(summary)

    if console:
        console.rule(style="bold green")
        console.print(Panel(
            f"[bold]Tasks:[/bold] {len(DEMO_QUERIES)}\n"
            f"[bold]Input tokens:[/bold]  {grand_in:,}\n"
            f"[bold]Output tokens:[/bold] {grand_out:,}\n"
            f"[bold]Total tokens:[/bold]  {grand_in + grand_out:,}\n\n"
            f"[dim]Logged to {TOKEN_LOG_PATH}[/dim]",
            title="[bold green]🔢 Token Usage — Demo Run[/bold green]",
            border_style="green",
            padding=(1, 2),
        ))
    else:
        _print(summary)


def main() -> None:
    if "--demo" in sys.argv:
        _demo_mode()
        return

    initial = None
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        initial = " ".join(sys.argv[1:])

    ralph_loop(initial_query=initial, persona=os.environ.get("KAI_PERSONA", "Professional"))


if __name__ == "__main__":
    main()
