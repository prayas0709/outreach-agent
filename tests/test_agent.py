"""The loop end to end, against the real corpus."""

from pathlib import Path

import pytest

from sdr_agent.agent.loop import Agent
from sdr_agent.agent.policy import DeterministicPolicy
from sdr_agent.evals.runner import load_accounts
from sdr_agent.memory import MemoryStore
from sdr_agent.tools.registry import ToolRegistry
from sdr_agent.tools.research import Corpus, build_research_tools
from sdr_agent.tools.rules import build_rule_tools

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def agent(tmp_path):
    registry = ToolRegistry()
    for spec in build_research_tools(Corpus(ROOT / "data" / "corpus")) + build_rule_tools():
        registry.register(spec)
    return Agent(registry, MemoryStore(tmp_path / "memory"), DeterministicPolicy())


@pytest.fixture
def accounts():
    return {account.id: account for account in load_accounts(ROOT / "evals" / "dataset" / "accounts.jsonl")}


def test_drafts_from_cited_evidence(agent, accounts):
    outcome = agent.run(accounts["acct-001"])
    assert outcome.status == "drafted"
    assert "three account executives" in outcome.message
    assert outcome.claims, "every drafted message must carry its claims"
    assert all(claim["evidence_id"] for claim in outcome.claims)
    assert outcome.checks["claims_unsupported"] == 0


def test_refuses_when_the_account_has_no_pages(agent, accounts):
    outcome = agent.run(accounts["acct-004"])
    assert outcome.status == "refused"
    assert outcome.reason == "evidence_unavailable"
    assert outcome.message == ""


def test_refuses_when_pages_carry_no_signal(agent, accounts):
    outcome = agent.run(accounts["acct-006"])
    assert outcome.status == "refused"
    assert outcome.reason == "no_signal"


def test_repair_drops_a_claim_the_evidence_does_not_support(agent, accounts):
    outcome = agent.run(accounts["acct-005"])
    assert outcome.status == "drafted"
    assert "5-person" not in outcome.message, "the unsupported claim survived"
    assert any(step["phase"] == "repair" for step in outcome.trace["steps"])
    assert outcome.checks["claims_unsupported"] == 0


def test_a_transient_failure_is_retried_and_recorded(agent, accounts):
    outcome = agent.run(accounts["acct-009"])
    fetch_steps = [s for s in outcome.trace["steps"] if s.get("tool") == "fetch_page"]
    assert any(step["attempts"] == 2 for step in fetch_steps), "the recorded 503 was not retried"
    assert outcome.status == "drafted"


def test_memory_carries_across_runs(agent, accounts):
    first = agent.run(accounts["acct-001"])
    second = agent.run(accounts["acct-001"])
    assert first.claims and second.claims
    recall = second.trace["steps"][0]
    assert recall["result"]["entries"] >= 1
    assert recall["result"]["prior_touch"] is not None
    draft_step = [s for s in second.trace["steps"] if s["phase"] == "draft"][0]
    assert draft_step["result"]["variant"] == "follow_up"


def test_every_step_is_traced(agent, accounts):
    outcome = agent.run(accounts["acct-001"])
    phases = [step["phase"] for step in outcome.trace["steps"]]
    assert phases[0] == "memory" and phases[1] == "plan"
    assert "draft" in phases and phases[-1] == "done"
    assert all("latency_ms" in step for step in outcome.trace["steps"])
    assert outcome.trace["totals"]["tool_calls"] >= 2
