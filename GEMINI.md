# Workspace Rules (GEMINI.md)

## Environment & Tooling
- OS: Windows (PowerShell). Python 3.11 only.
- Package manager: `uv` ONLY. Never use `pip`, `pip install`, or `requirements.txt`.
- File encoding: UTF-8 (no BOM) for all files. Never create or write files using PowerShell `>` redirection.
- Secrets: Never read, print, log, or commit `.env` or any API keys.

## Engineering Discipline
- Before writing code, output a short numbered plan (3–6 bullets).
- After finishing, output a concise summary: files created/modified, commands run with raw output, and any assumptions made.
- Write plain-language docstrings on every public class and function explaining what it does and why.
- Do NOT add extra features, abstractions, or new dependencies beyond what the current module prompt specifies. If a new dependency seems needed, stop and ask first.
- Do NOT modify files outside the current module's stated scope unless explicitly instructed.

## Testing & Verification
- Unit tests (`uv run pytest -q`) must make zero network calls and zero model downloads. Use mocked transports, fake embedders, and in-memory stores.
- Never invent or estimate benchmark numbers, latency figures, or test results. Every reported metric must come from a command you actually ran, with raw output shown.

## Live API Runs (Groq)
- Before running any script that calls a live API, print the exact estimated API call count and wait for explicit user confirmation.
- All batch/eval scripts must support resuming from a saved JSONL checkpoint and must log failures clearly (never drop failed cases silently).