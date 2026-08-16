# French PII Gateway

A local French PII detection/masking model — the pre-LLM gateway for French
companies whose compliance rules forbid sending raw text to cloud APIs.
Mask locally → cloud LLM works on placeholders → unmask locally (v2+).

Moat by physics: inference is fully local, zero network calls, verifiable
(`docker run --network=none`). Demo of that claim lands here at week 5.

Status: early scaffolding (Week 1). Not yet functional.

See `decisions.md` for the reasoning behind key technical choices.
