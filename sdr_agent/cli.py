"""Command line: run the agent over accounts, run the eval set, export the demo data."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from sdr_agent.agent.loop import Account, Agent
from sdr_agent.agent.policy import DeterministicPolicy, LLMPolicy
from sdr_agent.evals.runner import evaluate, load_accounts, load_labels
from sdr_agent.memory import MemoryStore
from sdr_agent.tools.registry import ToolRegistry
from sdr_agent.tools.research import Corpus, build_research_tools
from sdr_agent.tools.rules import build_rule_tools
from sdr_agent.trace import write_json

ROOT = Path(__file__).resolve().parent.parent


def build_agent(args, memory_dir: Path) -> Agent:
    registry = ToolRegistry()
    for spec in build_research_tools(Corpus(args.corpus)) + build_rule_tools():
        registry.register(spec)
    if args.policy == "llm":
        policy = LLMPolicy(registry)
    else:
        policy = DeterministicPolicy()
    return Agent(registry, MemoryStore(memory_dir), policy)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sdr_agent")
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpus"))
    parser.add_argument("--memory", default=str(ROOT / "data" / "memory"))
    parser.add_argument("--policy", default="deterministic", choices=["deterministic", "llm"])
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run the agent over a list of accounts")
    run_parser.add_argument("--accounts", default=str(ROOT / "evals" / "dataset" / "accounts.jsonl"))
    run_parser.add_argument("--out", default=str(ROOT / "docs" / "data" / "run.json"))
    run_parser.add_argument("--reset-memory", action="store_true")

    eval_parser = sub.add_parser("eval", help="run the labelled eval set and score it")
    eval_parser.add_argument("--out", default=str(ROOT / "docs" / "data" / "eval.json"))

    args = parser.parse_args(argv)
    memory_dir = Path(args.memory)

    if getattr(args, "reset_memory", False) and memory_dir.exists():
        shutil.rmtree(memory_dir)

    agent = build_agent(args, memory_dir)

    if args.command == "run":
        accounts = load_accounts(Path(args.accounts))
        outcomes = [agent.run(account) for account in accounts]
        write_json(Path(args.out), {
            "policy": getattr(agent.policy, "name", "custom"),
            "corpus": str(Path(args.corpus).name),
            "accounts": [outcome.as_dict() for outcome in outcomes],
        })
        print(f"ran {len(outcomes)} accounts -> {args.out}")
        for outcome in outcomes:
            print(f"  {outcome.account_id:<12} {outcome.status:<8} {outcome.reason}")
        return 0

    accounts = load_accounts(ROOT / "evals" / "dataset" / "accounts.jsonl")
    labels = load_labels(ROOT / "evals" / "dataset" / "labels.jsonl")
    report = evaluate(agent, accounts, labels)
    write_json(Path(args.out), report)
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
