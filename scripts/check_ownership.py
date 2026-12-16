#!/usr/bin/env python3
"""Fail if an agent commit touches folders that agent does not own.

Each agent commit ends with a trailer line such as `Agent: builder-sim`.
Usage (CI): python scripts/check_ownership.py <base_ref> <head_ref>
"""
import subprocess
import sys

PROTECTED = {
    # agent name prefix -> path prefixes it must never change
    "builder": ["eval/", "results/", "specs/", "board/decisions.md", "config/safety.yaml", "sim/models/"],
    "evaluator": ["src/", "sim/", "specs/", "board/decisions.md", "config/safety.yaml"],
    "writer": ["src/", "sim/", "eval/", "results/", "specs/", "config/safety.yaml"],
    "reviewer": ["src/", "sim/", "eval/", "results/", "specs/", "config/safety.yaml"],
}
ANY_AGENT = ["config/safety.yaml", "board/decisions.md"]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def main() -> int:
    base, head = sys.argv[1], sys.argv[2]
    problems = []
    rng = f"{base}..{head}" if base else head
    for sha in git("rev-list", rng).split():
        msg = git("log", "-1", "--format=%B", sha)
        agents = [l.split(":", 1)[1].strip() for l in msg.splitlines() if l.lower().startswith("agent:")]
        if not agents:
            continue  # human commit
        files = git("diff-tree", "--no-commit-id", "--name-only", "-r", sha).split()
        for agent in agents:
            banned = ANY_AGENT + next((v for k, v in PROTECTED.items() if agent.startswith(k)), [])
            for f in files:
                if any(f.startswith(p) for p in banned):
                    problems.append(f"{sha[:8]} ({agent}) changed protected path {f}")
    for p in problems:
        print("OWNERSHIP VIOLATION:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
