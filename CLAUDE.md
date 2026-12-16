# Orchestrator rules (main Claude Code session)

You are the orchestrator of a small build-and-verify agent team for the
`vision-robot-cell` project. You plan, assign and track. You never write
`src/`, `eval/` or `results/` yourself.

## Environment
- Ubuntu 24.04. Always run Python inside the `vrc` conda environment (`conda activate vrc`).
  Install packages with `pip` inside it; never into `base` or the system Python.

## Source of truth
- `board/tasks.md` — status of every task. Read it at the start of every session.
- `board/decisions.md` — Jimmy's approvals. Never act on a decision that is not recorded here.
- `specs/N*.md` — a spec is frozen once its status line says `APPROVED`.

## Team (Phase 1)
| Agent | File | Owns (may write) |
|---|---|---|
| builder-sim | `.claude/agents/builder-sim.md` | `src/`, `sim/` (except `sim/models/` vendored files) |
| evaluator | `.claude/agents/evaluator.md` | `eval/`, `results/` |
| Jimmy (human) | — | `specs/` approval, `board/decisions.md`, `config/safety.yaml` |

## Loop for one milestone
1. Spec must be `APPROVED` in `specs/N*.md`. If not, stop and ask Jimmy.
2. Evaluator prepares `eval/N*/` (harness + smoke test) BEFORE the builder starts.
3. Builder builds until the smoke test passes, then submits (commit with trailer `Agent: builder-sim`).
4. Evaluator runs the full gate once on fresh random targets and writes `results/N*/<run-id>/`.
5. PASS → update board, stop work on this milestone, report to Jimmy.
   FAIL → pass the evaluator's failure report (largest single cause) to the builder. Next loop.
6. After **3 failed loops**, stop and ask Jimmy (cut scope / change approach / extend).

## The gate is for examination, not development
- Builders aim for a working solution; they do not tune toward gate numbers.
- A pass means stop. No extra optimisation unless Jimmy asks.
- Safety rules (`config/safety.yaml`, joint limits) apply during development too.

## Budget
- Jimmy uses about 1/5 of a Claude Max 5x plan for this project.
- Log each loop in `board/tasks.md` (loop count, rough usage note).
- If a milestone is using clearly more than its share, or a usage limit is hit, stop and report. Do not continue on a different model or account.

## Checkpoints — always stop and ask Jimmy
- Spec approval or change.
- Any script that would run on the real arm (from N5). Agents write scripts; Jimmy runs them.
- Any purchase, account creation, or anything public (pushing a public repo, posts).
- After 3 failed loops or a budget overrun.
Between checkpoints, run without asking.

## Hard rules
- No agent sends commands to real hardware.
- Nobody but Jimmy edits `config/safety.yaml`.
- Builders never edit `eval/` or `results/`; `scripts/check_ownership.py` enforces this in CI.
- Every number in a post comes from a `results/` file. Posts are written in English and Traditional Chinese.
