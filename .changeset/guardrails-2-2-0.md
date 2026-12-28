---
"pydantic-ai-guardrails": minor
---

Detect prompt injection in tool and MCP results with `DetectPromptInjection(scan=['prompt', 'tool_results'])`. The detector reads disguised text (invisible Unicode, full-width letters, JSON escapes) the way a model does. Input guardrails also check text files and unanswered prompts in `message_history`. Count decisions with the `guardrail.decisions` OpenTelemetry metric, and name what a custom guardrail found with `Violation`. Requires pydantic-ai 2.84+.
