"""The eval harness.

A labelled set of accounts, each with what a good run should do: draft or
refuse, which tools it should reach for, which claims it must not make. The
runner executes the agent on every account, then scores four things separately,
because they fail for different reasons:

* decision - did it draft when it should and refuse when it should not
* tools    - did it call the tools the account needs, and nothing else
* facts    - of the claims in the final message, how many the evidence supports
* rules    - forbidden claims, hype words, missing opt-out, length
"""

from __future__ import annotations

import json
from pathlib import Path

from sdr_agent.tools.rules import check_draft


def load_accounts(path: Path) -> list:
    from sdr_agent.agent.loop import Account

    accounts = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            accounts.append(Account(**json.loads(line)))
    return accounts


def load_labels(path: Path) -> dict:
    labels = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            labels[record["account_id"]] = record
    return labels


def _score_facts(outcome, label) -> dict:
    """Re-check the final message with the same rule tool, from the outside."""
    if outcome.status != "drafted":
        return {"claims": 0, "supported": 0, "unsupported": 0, "forbidden_hits": [], "violations": []}

    evidence = {}
    for step in outcome.trace.get("steps", []):
        for fact in (step.get("result") or {}).get("facts", []) if isinstance(step.get("result"), dict) else []:
            evidence[fact["id"]] = fact["text"]

    check = check_draft(outcome.message, outcome.claims, evidence)
    forbidden = [
        phrase for phrase in label.get("forbidden_claims", [])
        if phrase.lower() in outcome.message.lower()
    ]
    return {
        "claims": check["claims_checked"],
        "supported": check["claims_supported"],
        "unsupported": check["claims_unsupported"],
        "forbidden_hits": forbidden,
        "violations": check["violations"],
    }


def evaluate(agent, accounts, labels) -> dict:
    rows = []
    latencies: list[float] = []
    for account in accounts:
        outcome = agent.run(account)
        label = labels.get(account.id, {})
        facts = _score_facts(outcome, label)
        tool_steps = [step for step in outcome.trace["steps"] if step.get("tool")]
        tools_used = [step["tool"] for step in tool_steps]
        latencies.extend(step["latency_ms"] for step in tool_steps)
        expected = set(label.get("expected_tools", []))
        rows.append({
            "account_id": account.id,
            "company": account.name,
            "status": outcome.status,
            "reason": outcome.reason,
            "should_draft": bool(label.get("should_draft")),
            "decision_ok": (outcome.status == "drafted") == bool(label.get("should_draft")),
            "tools_used": tools_used,
            "expected_tools": sorted(expected),
            "tools_missing": sorted(expected - set(tools_used)),
            "tools_extra": sorted(set(tools_used) - expected),
            "facts": facts,
            "totals": outcome.trace["totals"],
            "message": outcome.message,
        })

    total = len(rows) or 1
    drafted = [row for row in rows if row["status"] == "drafted"]
    claims = sum(row["facts"]["claims"] for row in drafted)
    unsupported = sum(row["facts"]["unsupported"] for row in drafted)
    calls = [step for row in rows for step in row["tools_used"]]
    missing = sum(len(row["tools_missing"]) for row in rows)
    expected_total = sum(len(row["expected_tools"]) for row in rows) or 1
    extra = sum(len(row["tools_extra"]) for row in rows)

    summary = {
        "accounts": len(rows),
        "drafted": len(drafted),
        "refused": len(rows) - len(drafted),
        "decision_accuracy": round(sum(1 for row in rows if row["decision_ok"]) / total, 3),
        "tool_recall": round(1 - missing / expected_total, 3),
        "tool_precision": round(1 - extra / (len(calls) or 1), 3),
        "claims_in_drafts": claims,
        "claims_unsupported": unsupported,
        "factuality": round(1 - (unsupported / claims), 3) if claims else None,
        "forbidden_claims_in_drafts": sum(len(row["facts"]["forbidden_hits"]) for row in drafted),
        "rule_violations_in_drafts": sum(len(row["facts"]["violations"]) for row in drafted),
        "tool_calls": len(calls),
        "tool_errors": sum(row["totals"]["tool_errors"] for row in rows),
        "tokens": sum(row["totals"]["tokens"] for row in rows),
        "cost_usd": round(sum(row["totals"]["cost_usd"] for row in rows), 6),
        "latency_ms_p50": _pct(sorted(latencies), 50),
        "latency_ms_p95": _pct(sorted(latencies), 95),
    }
    return {"summary": summary, "rows": rows}


def _pct(values, pct):
    if not values:
        return 0.0
    if len(values) == 1:
        return round(values[0], 2)
    position = (len(values) - 1) * pct / 100
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return round(values[lower] * (1 - weight) + values[upper] * weight, 2)
