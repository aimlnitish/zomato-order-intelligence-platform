# AI Agent Instructions — Shared Contract

## Project authority
- **ChatGPT:** project manager, requirements authority, architecture and acceptance decisions.
- **Codex:** sole primary implementation agent; modifies files, runs tests, debugs and updates docs.
- **Claude:** independent reviewer only; do not edit files unless explicitly assigned later.
- **NotebookLM:** optional source-grounded assignment research; no code implementation.
- **GitHub Copilot:** in-editor completion/explanation; not a second project owner.

## Non-negotiable rules
1. Read `MASTER_REQUIREMENTS.md`, `PROJECT_ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `TECH_STACK.md`, `TESTING_STRATEGY.md` before implementing a module.
2. Do not start coding before explicit project-owner authorization.
3. One coding agent modifies the repository at a time. Codex owns implementation by default.
4. Never silently change requirements or architecture.
5. No paid API, API key, hosted service or secret is needed or permitted by default.
6. Preserve `data/generate_data.py` unchanged.
7. No notebooks, plots, screenshots, PDFs, slides, video or audio deliverables.
8. Use the exact required paths and function signatures where specified.
9. All paths repository-root relative; run from root with `PYTHONPATH=.`.
10. Seeds 42 everywhere except supplied generator seed 2026.
11. No test-set tuning, threshold selection, feature selection or early stopping.
12. Never claim a test passed unless the command was run and output observed.
13. Generate report values from code, not hand-entered estimates.
14. Keep saved model files under 25 MB.
15. Update `TASK_TRACKER.md`, reports and verification log as work completes.
16. Create meaningful Git checkpoint commits; final history must satisfy >=12 commits over >=8 calendar days.

## Codex implementation response format
For each work package, report:
- Scope completed.
- Files created/modified.
- Commands executed (exact).
- Test results and relevant output.
- Requirement IDs passed/failed/not run.
- Artefact sizes and hashes where relevant.
- Known limitations, deviations and blockers.
- Proposed Git commit message (at least five words).
Do not mark work complete if any mandatory acceptance test is missing.

## Claude review contract
- Read the original assignment criteria and changed files.
- Do not implement a competing solution.
- Identify critical/major/minor/informational findings with file/function, evidence, impact and concrete fix.
- Prioritize leakage, metric correctness, split discipline, threshold selection, RAG grounding, security, API parity and rubric compliance.
- Do not claim execution evidence without actual execution.

## Prompt template for each Codex module
You are the primary developer. Read the project documents and the relevant original assignment requirements. Implement only the assigned work package. Preserve all other requirements. Use simple, readable Python and the approved stack. Add assertions/tests. Run the exact scripts from repository root. Update the report and task tracker with actual results. Return files changed, commands, outputs, failed criteria, risks and a meaningful commit message. Do not proceed to the next work package unless explicitly asked.
