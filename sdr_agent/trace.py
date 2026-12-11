"""The trace: one record per step, written as the run happens.

Nothing in the demo is reconstructed after the fact. Each step carries the plan
text, the tool, the arguments, the result or the error, the latency and the
model cost, and the trace is the same object the agent used while running.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Step:
    index: int
    phase: str
    plan: str
    tool: str | None = None
    args: dict | None = None
    ok: bool | None = None
    result: object = None
    error: dict | None = None
    latency_ms: float = 0.0
    attempts: int = 1
    tokens: int = 0
    cost_usd: float = 0.0
    memory_delta: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "phase": self.phase,
            "plan": self.plan,
            "tool": self.tool,
            "args": self.args,
            "ok": self.ok,
            "result": self.result,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "attempts": self.attempts,
            "tokens": self.tokens,
            "cost_usd": self.cost_usd,
            "memory_delta": self.memory_delta,
        }


class Recorder:
    """Collects steps for one account run."""

    def __init__(self, account_id: str) -> None:
        self.account_id = account_id
        self.steps: list[Step] = []

    def step(
        self,
        phase: str,
        plan: str,
        *,
        tool: str | None = None,
        args: dict | None = None,
        ok: bool | None = None,
        result: object = None,
        error: dict | None = None,
        latency_ms: float = 0.0,
        attempts: int = 1,
        tokens: int = 0,
        cost_usd: float = 0.0,
        memory_delta: list[str] | None = None,
    ) -> Step:
        record = Step(
            index=len(self.steps) + 1,
            phase=phase,
            plan=plan,
            tool=tool,
            args=args,
            ok=ok,
            result=result,
            error=error,
            latency_ms=latency_ms,
            attempts=attempts,
            tokens=tokens,
            cost_usd=cost_usd,
            memory_delta=memory_delta or [],
        )
        self.steps.append(record)
        return record

    def totals(self) -> dict:
        tool_steps = [step for step in self.steps if step.tool]
        latencies = sorted(step.latency_ms for step in tool_steps)
        return {
            "steps": len(self.steps),
            "tool_calls": len(tool_steps),
            "tool_errors": sum(1 for step in tool_steps if step.ok is False),
            "tokens": sum(step.tokens for step in self.steps),
            "cost_usd": round(sum(step.cost_usd for step in self.steps), 6),
            "latency_ms_total": round(sum(step.latency_ms for step in tool_steps), 2),
            "latency_ms_p50": percentile(latencies, 50),
            "latency_ms_p95": percentile(latencies, 95),
        }

    def as_dict(self) -> dict:
        return {
            "account_id": self.account_id,
            "steps": [step.as_dict() for step in self.steps],
            "totals": self.totals(),
        }


def percentile(values: list[float], pct: int) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return round(values[0], 2)
    position = (len(values) - 1) * pct / 100
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return round(values[lower] * (1 - weight) + values[upper] * weight, 2)


def write_json(path: Path, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
