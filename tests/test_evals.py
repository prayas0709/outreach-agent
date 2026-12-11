"""The eval harness scores the labelled set."""

from pathlib import Path

from sdr_agent.agent.loop import Agent
from sdr_agent.agent.policy import DeterministicPolicy
from sdr_agent.evals.runner import evaluate, load_accounts, load_labels
from sdr_agent.memory import MemoryStore
from sdr_agent.tools.registry import ToolRegistry
from sdr_agent.tools.research import Corpus, build_research_tools
from sdr_agent.tools.rules import build_rule_tools

ROOT = Path(__file__).resolve().parent.parent


def build_agent(tmp_path):
    registry = ToolRegistry()
    for spec in build_research_tools(Corpus(ROOT / "data" / "corpus")) + build_rule_tools():
        registry.register(spec)
    return Agent(registry, MemoryStore(tmp_path / "memory"), DeterministicPolicy())


def test_eval_scores_the_labelled_set(tmp_path):
    report = evaluate(
        build_agent(tmp_path),
        load_accounts(ROOT / "evals" / "dataset" / "accounts.jsonl"),
        load_labels(ROOT / "evals" / "dataset" / "labels.jsonl"),
    )
    summary = report["summary"]
    assert summary["accounts"] == 12
    assert summary["decision_accuracy"] == 1.0
    assert summary["claims_unsupported"] == 0
    assert summary["forbidden_claims_in_drafts"] == 0
    assert summary["rule_violations_in_drafts"] == 0
    assert len(report["rows"]) == 12
    assert all("totals" in row for row in report["rows"])
