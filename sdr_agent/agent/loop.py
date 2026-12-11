"""The agent loop.

For one account: recall what we already know, let the policy pick a tool, run
it, fold the result into short-term memory, repeat until the policy is done,
then decide between drafting and refusing, check the draft against the rules,
repair it once if the checker objects, and write the outcome to long-term
memory. Every step lands in the trace as it happens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sdr_agent.agent.drafting import Draft, draft_message, repair
from sdr_agent.agent.policy import Action, AgentState, DeterministicPolicy, PolicyError
from sdr_agent.memory import MemoryStore, RunMemory
from sdr_agent.trace import Recorder

MAX_REPAIRS = 2
SUMMARY_CHARS = 900


@dataclass
class Account:
    id: str
    name: str
    contact_name: str
    contact_title: str
    segment: str
    notes: str = ""


@dataclass
class Outcome:
    account_id: str
    company: str
    status: str
    reason: str
    message: str = ""
    claims: list[dict] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "account_id": self.account_id,
            "company": self.company,
            "status": self.status,
            "reason": self.reason,
            "message": self.message,
            "claims": self.claims,
            "evidence_ids": self.evidence_ids,
            "checks": self.checks,
            "trace": self.trace,
        }


class Agent:
    def __init__(
        self,
        registry: Any,
        memory_store: MemoryStore,
        policy: Any = None,
        *,
        max_retries: int = 1,
        min_signals: int = 1,
    ) -> None:
        self.registry = registry
        self.store = memory_store
        self.policy = policy or DeterministicPolicy()
        self.max_retries = max_retries
        self.min_signals = min_signals

    # ---------------------------------------------------------------- research

    def run(self, account: Account) -> Outcome:
        recorder = Recorder(account.id)
        memory = RunMemory()
        history = self.store.history(account.id)
        prior_touch = self.store.last_touch(account.id)

        recorder.step(
            "memory",
            f"Recall what we already know about {account.name}.",
            result={
                "entries": len(history),
                "prior_touch": prior_touch,
                "kinds": sorted({entry.get("kind", "?") for entry in history}),
            },
        )

        state = AgentState(account=account, memory=memory, prior_touch=prior_touch)
        recorder.step(
            "plan",
            f"Research {account.name}, then either draft a first message from cited evidence "
            f"or refuse if there is none.",
            result={"policy": getattr(self.policy, "name", "custom"), "max_steps": self.policy.max_steps},
        )

        steps = 0
        while steps < self.policy.max_steps:
            try:
                action = self.policy.choose(state)
            except PolicyError as error:
                recorder.step("policy", "The policy failed; stop researching.", ok=False,
                              error={"code": "policy_error", "message": str(error), "retryable": False})
                return self._finish(account, recorder, memory, status="refused",
                                    reason=f"policy_error: {error}", prior_touch=prior_touch)
            if action is None:
                break
            steps += 1
            self._execute(action, state, recorder, memory)

        return self._decide(account, recorder, memory, prior_touch)

    def _execute(self, action: Action, state: AgentState, recorder: Recorder, memory: RunMemory) -> None:
        call = self.registry.call(action.tool, action.args, retries=self.max_retries)
        memory.tool_calls += 1
        delta: list[str] = []

        if call.ok and action.tool == "search_company":
            state.searched = True
            state.urls = list(call.value.get("urls", []))
            result = {"company": call.value.get("company"), "urls": state.urls}
        elif call.ok and action.tool == "fetch_page":
            page = call.value
            state.fetched.append(action.args["url"])
            memory.visited_urls.append(action.args["url"])
            for fact in page.get("facts", []):
                before = len(memory.facts)
                memory.remember_fact(fact)
                if len(memory.facts) > before:
                    delta.append(fact["id"])
            result = {
                "title": page.get("title"),
                "url": page.get("url"),
                "text": page.get("text", "")[:SUMMARY_CHARS],
                "facts": page.get("facts", []),
            }
        elif call.ok:
            result = call.value
        else:
            state.last_error = call.error
            if action.tool == "search_company":
                # One attempt is enough: retrying a not_found just burns the step budget.
                state.searched = True
            result = None

        recorder.step(
            "tool",
            action.rationale,
            tool=action.tool,
            args=action.args,
            ok=call.ok,
            result=result,
            error=call.error,
            latency_ms=call.latency_ms,
            attempts=call.attempts,
            tokens=action.tokens,
            cost_usd=action.cost_usd,
            memory_delta=delta,
        )

    # ----------------------------------------------------------------- decide

    def _decide(self, account: Account, recorder: Recorder, memory: RunMemory, prior_touch: dict | None) -> Outcome:
        if not memory.has_enough_evidence(self.min_signals):
            reason = "evidence_unavailable" if memory.tool_calls == 0 or not memory.facts else "no_signal"
            recorder.step(
                "refuse",
                "No citable signal in the evidence, so there is nothing honest to open with.",
                ok=True,
                result={"reason": reason, "facts_found": len(memory.facts), "signals": len(memory.signals())},
            )
            return self._finish(account, recorder, memory, status="refused", reason=reason, prior_touch=prior_touch)

        draft = draft_message(account, memory.signals(), prior_touch)
        recorder.step(
            "draft",
            f"Write the {draft.variant.replace('_', ' ')} from {len(draft.claims)} cited claim(s).",
            result=draft.as_dict(),
        )

        checks = self._check(draft, memory)
        attempts = 0
        while not checks.get("ok", False) and attempts < MAX_REPAIRS:
            attempts += 1
            repaired = repair(draft, checks.get("violations", []))
            recorder.step(
                "repair",
                f"The checker rejected {len(checks.get('violations', []))} thing(s); drop the failing "
                f"claims and rebuild the body.",
                result={"dropped_claims": len(draft.claims) - len(repaired.claims), "kept": len(repaired.claims)},
            )
            draft = repaired
            if not draft.claims:
                break
            checks = self._check(draft, memory)

        if not draft.claims:
            recorder.step("refuse", "Every claim failed the checker, so no message is sent.",
                          ok=True, result={"reason": "no_supported_claim"})
            return self._finish(account, recorder, memory, status="refused",
                                reason="no_supported_claim", prior_touch=prior_touch)

        return self._finish(account, recorder, memory, status="drafted", reason="ok",
                            draft=draft, checks=checks, prior_touch=prior_touch)

    def _check(self, draft: Draft, memory: RunMemory) -> dict:
        call = self.registry.call(
            "check_draft",
            {"text": draft.text, "claims": draft.claims, "evidence": memory.evidence},
        )
        if not call.ok:
            return {"ok": False, "violations": [dict(call.error or {}, rule="check_failed")], "claims_checked": 0,
                    "claims_supported": 0, "claims_unsupported": 0, "words": 0}
        return call.value

    # ----------------------------------------------------------------- finish

    def _finish(
        self,
        account: Account,
        recorder: Recorder,
        memory: RunMemory,
        *,
        status: str,
        reason: str,
        draft: Draft | None = None,
        checks: dict | None = None,
        prior_touch: dict | None = None,
    ) -> Outcome:
        writes = []
        if status == "drafted" and draft is not None:
            self.store.append(account.id, {
                "kind": "touch",
                "month": "this week",
                "variant": draft.variant,
                "evidence_ids": [claim["evidence_id"] for claim in draft.claims],
                "account": account.name,
            })
            writes.append("touch")
        elif status == "refused":
            self.store.append(account.id, {
                "kind": "refusal",
                "reason": reason,
                "account": account.name,
            })
            writes.append("refusal")

        recorder.step(
            "memory_write",
            "Persist the outcome so the next run on this account starts from it.",
            result={"wrote": writes},
        )
        recorder.step(
            "done",
            f"{status} ({reason})",
            result={
                "status": status,
                "reason": reason,
                "checks": checks or {},
                "evidence_ids": [fact["id"] for fact in memory.facts],
            },
        )

        return Outcome(
            account_id=account.id,
            company=account.name,
            status=status,
            reason=reason,
            message=draft.text if draft else "",
            claims=draft.claims if draft else [],
            evidence_ids=[fact["id"] for fact in memory.facts],
            checks=checks or {},
            trace=recorder.as_dict(),
        )
