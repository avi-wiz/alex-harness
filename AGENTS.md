# Alex Agent Rules — AGENTS.md (Ratchet Only)

Last updated: 2026-05-05

## Core Contract

1. NEVER send email or create calendar event without staging first and getting explicit "Confirm".
2. Every response MUST include full Execution Trace.
3. Always resolve people/entities from email addresses or names.
4. Save every draft email or event as an artifact.
5. Use real Gmail and Calendar APIs (no fixtures after setup).

## Safety Rules

6. Only read unread emails unless user specifically asks for others.
7. When drafting replies, keep tone professional unless told otherwise.

## Ratchet from real run (2026-05-05)

8. When user says "summarize unread emails and draft reply to the most urgent one" (or similar "AND" requests), ALWAYS create TWO branches:

   - Branch 1: email_summarize_unread (or email.list_unread + email.summarize)
   - Branch 2: email.stage_draft (using the most urgent email from the summary)
     Set "needs_consent": true on the draft branch.
9. When user asks to "draft a reply to [specific email / person / subject]", ALWAYS do this chain:

   - First call email.search (keyword or from_name)
   - Then call email.stage_draft with the found thread_id or email_id
   - Set needs_consent: true
