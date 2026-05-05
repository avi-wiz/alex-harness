# alex-harness

A small, opinionated agent harness exploring how an LLM-driven assistant ("Alex") can act safely against real Gmail and Google Calendar APIs. This document is written for the CTO: it explains the architecture, the invariants we lean on, and the path to extending the harness with more capabilities.

The whole runtime is one file ([harness.py](harness.py), ~1500 lines) plus a small [skills/](skills/) package. There is no framework — by design.

---

## 1. Mental model

Five primitives, composed in a single ReAct loop wrapped in a Ralph (re-injection) continuation:

| Primitive | Where it lives | Purpose |
|---|---|---|
| **State** | filesystem — [traces/](traces/), [artifacts/](artifacts/), [AGENTS.md](AGENTS.md), git | The agent's memory. No DB. |
| **Skills** | MCP-style registry in [skills/mcp_registry.py](skills/mcp_registry.py) | The agent's tools. Local callables today, MCP servers tomorrow — same interface. |
| **Loop** | `process_query` + `ralph_loop` in [harness.py](harness.py) | Reason → Act → Observe per turn; Ralph re-injects goal + AGENTS.md + last trace each iteration. |
| **Hooks** | `HookRegistry` in [harness.py:160](harness.py#L160) | pre/post interception around `act` and `surface` — consent staging, persona, evaluator, artifact save. |
| **Trace** | `ExecutionTrace` in [harness.py:76](harness.py#L76) | Every step (reason, skill_call, hook, observe, surface, consent) is recorded **before** the surface response is rendered. |

### The contract that holds it together

Every skill is `fn(params: dict, trace: ExecutionTrace) -> dict`. That's it. The registry handles instrumentation ([skills/mcp_registry.py:54](skills/mcp_registry.py#L54)) so a skill author never has to think about timing, error capture, or trace stitching.

### Why a Ralph loop, not just ReAct

After every turn, the next turn re-receives: the original goal, the current [AGENTS.md](AGENTS.md), and a summary of the previous trace. This means rules added to AGENTS.md (manually or via the self-improvement skill) take effect on the very next turn without code changes. AGENTS.md is the agent's editable system prompt.

---

## 2. One turn, end-to-end

Tracing through `process_query` ([harness.py:372](harness.py#L372)):

1. **Reason / Plan.** A single Claude call ([skills/llm_planner.py](skills/llm_planner.py)) produces `intents[]` and `plan[]`. On any failure it falls back to a deterministic local planner — the loop never stalls.
2. **Pre-hook: consent staging.** `hook_consent_stage` ([harness.py:201](harness.py#L201)) walks the plan and rewrites any `write`-tagged skill that isn't already `staged` into a stage-first variant. Invariant #1 from AGENTS.md is enforced structurally, not by prompting.
3. **Act.** Plan steps execute branch-by-branch through the registry. Each call writes a `skill_call` step to the trace with params, output, latency, status. Search-result sentinels (`from_search_result_0`) are resolved before exec so the planner can chain `email.search → email.stage_draft` without seeing real IDs.
4. **Observe.** Branch results are aggregated into a `surface` dict.
5. **Post-hooks.** `persona_inject`, `trace_render`, `evaluator_score`, `artifact_save` run in order ([harness.py:801](harness.py#L801)).
6. **Consent.** Staged writes surface as `consent_prompts`. In Ralph mode the user types `confirm`/`cancel`; in `--demo` mode `auto_consent=True` commits immediately. Either way, commits go through `email.commit_draft` / `calendar.commit_event`.
7. **Persist.** The trace is written to [traces/<trace_id>.json](traces/) and a summary is stashed for the next iteration's Ralph re-injection.

Every 5 iterations, `trace.analyze` runs as a meta-skill and proposes AGENTS.md additions ([harness.py:690](harness.py#L690)). The CTO-relevant point: the harness watches itself and surfaces ratchet candidates; humans decide whether to commit them.

---

## 3. Safety model

Three layers, in order of trust:

1. **AGENTS.md** — declarative rules, re-injected every turn. Currently 9 rules. Cheap to add; the LLM follows them.
2. **Hooks** — structural enforcement. `hook_consent_stage` cannot be bypassed by a misbehaving prompt: it rewrites the plan before any skill executes.
3. **Skill tags** — `write` / `staged` / `read`. The hook layer keys off these. A skill author marking a write skill as `read` is the single point of failure; we treat tags as part of code review.

No write skill commits without a `staged_id` + `consent_token`. There is no path to `email.commit_draft` that doesn't first go through `email.stage_draft` and a consent prompt.

---

## 4. Repo layout

```
alex-harness/
  harness.py              # entire runtime: trace, hooks, planner glue, Ralph loop, renderers
  AGENTS.md               # editable rules — re-injected every turn
  skills/
    mcp_registry.py       # SkillSpec + invoke() with trace instrumentation
    llm_planner.py        # Claude-backed reason+plan, with deterministic fallback
    email_tools.py        # Gmail API wrappers
    calendar_tools.py     # Google Calendar API wrappers
    google_api_tools.py   # OAuth, token refresh, shared client
    fixtures.py           # skill implementations (some real-API, some stubbed)
  credentials.json        # OAuth client (gitignored in real setup)
  token.json              # OAuth token cache
  traces/                 # one JSON per turn — full execution trace
  artifacts/              # rendered surfaces (Markdown + JSON) per trace
```

---

## 5. Running it

```bash
python harness.py                           # interactive Ralph loop
python harness.py "summarize unread emails" # seeded query, then loop
python harness.py --demo                    # non-interactive sweep over fixtures
```

Token usage is logged to [traces/token_usage.log](traces/token_usage.log) per turn and totaled at end of `--demo`.

---

## 6. Adding a new capability

Three patterns, in increasing order of effort.

### 6a. Tighten behavior with a rule (zero code)

Edit [AGENTS.md](AGENTS.md), add a numbered rule, commit. It takes effect next turn. Use this for: tone shifts, scoping defaults ("only read unread unless asked"), required chains ("always search before drafting"). Rule #8 and #9 were added this way after observing real-run failures.

### 6b. Add a new skill

A skill is a function and a registration. To add, e.g., `email.archive`:

1. **Implement** in [skills/email_tools.py](skills/email_tools.py):
   ```python
   def skill_email_archive(params: dict, trace) -> dict:
       email_id = params["email_id"]
       ...  # call Gmail API
       return {"archived": True, "email_id": email_id}
   ```
2. **Register** in [skills/mcp_registry.py](skills/mcp_registry.py) `_bootstrap_default_skills`:
   ```python
   reg.add_skill(SkillSpec(
       name="email.archive",
       description="Archive an email by id.",
       input_schema={"email_id": "str"},
       output_schema={"archived": "bool"},
       fn=email_tools.skill_email_archive,
       tags=["write", "email"],   # 'write' → consent hook will force staging
   ))
   ```
3. **Teach the planner** by adding the skill name + a one-liner to the planner's system prompt in [skills/llm_planner.py](skills/llm_planner.py). The LLM now picks it up.
4. **(Optional) Render** — if the result needs custom UI, add a renderer in [harness.py](harness.py) alongside `_render_staged_draft` and dispatch from `_render_branch`.

That's it. Trace, latency, error capture, consent staging, and artifact persistence are all free.

### 6c. Add a new hook

Hooks fire at `pre:act` and `post:surface`. To, e.g., redact PII before rendering:

```python
def hook_pii_redact(ctx, trace):
    ctx["surface"] = redact(ctx["surface"])
    return ctx

# in _default_hooks():
h.register_post("surface", hook_pii_redact)
```

Hooks are the right place for cross-cutting concerns: redaction, rate limiting, audit logging, A/B routing. They run inside the trace, so their cost and effect are visible.

### 6d. Add a new state surface

If a capability needs persistent memory beyond traces (e.g., a thread-level cache or a per-customer summary), prefer a directory under the repo root with a documented JSON shape. State-as-files keeps the harness inspectable, diffable, and trivially exportable. We have not yet needed a database.

---

## 7. Where this is heading (Phase 1 → Phase 2)

- **Phase 1 (now).** Single LLM call for reason+plan; skills are local callables; consent is structural.
- **Phase 2.** Skills migrate behind real MCP servers — same `SkillSpec` shape, registry talks over MCP. Hooks and trace plumbing don't change.
- **Phase 3.** Multi-agent: spawn sub-traces per branch, run in parallel, aggregate. The `branch` field on `TraceStep` already supports this; the loop is sequential today only because branches haven't been independent enough to need it.
- **Self-improvement.** `trace.analyze` already proposes AGENTS.md edits. The next step is gated auto-application: rules with N-of-M trace evidence get committed via PR, with a human approver.

---

## 8. Things to know if you're reviewing or extending

- **AGENTS.md is load-bearing.** It is not documentation; it is part of the prompt. Treat changes like prompt engineering, not docs.
- **Traces are the source of truth for debugging.** When something looks wrong on the surface, open `traces/<trace_id>.json` first. Every decision is in there.
- **The fallback planner exists for a reason.** If you change the planner's output schema, update both the LLM path and the deterministic fallback in [skills/llm_planner.py](skills/llm_planner.py) — otherwise a Claude outage breaks the whole loop.
- **Consent is non-negotiable.** Resist the urge to add a "trusted" skill that skips staging. The structural guarantee is the product.
