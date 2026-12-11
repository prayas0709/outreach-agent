"""Policies decide the next action. The loop executes it.

Two implementations of the same interface:

* DeterministicPolicy - a fixed research order derived from the goal state. It
  is what the committed runs and the eval harness use, because a stochastic
  policy makes two eval runs incomparable. It costs nothing and needs no key.
* LLMPolicy - asks a model, given the tool manifest and the run state, which
  tool to call next. Same interface, so the loop, the trace, the rules and the
  eval harness do not know which one is running.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


class PolicyError(Exception):
    """The policy could not produce a usable action."""


@dataclass
class Action:
    tool: str
    args: dict
    rationale: str
    tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class AgentState:
    """What a policy is allowed to look at when choosing the next action."""

    account: Any
    memory: Any
    urls: list[str] = field(default_factory=list)
    fetched: list[str] = field(default_factory=list)
    searched: bool = False
    prior_touch: dict | None = None
    last_error: dict | None = None

    def next_url(self) -> str | None:
        for url in self.urls:
            if url not in self.fetched:
                return url
        return None

    def summary(self) -> dict:
        return {
            "account": {
                "id": self.account.id,
                "company": self.account.name,
                "contact": self.account.contact_name,
                "title": self.account.contact_title,
                "segment": self.account.segment,
                "notes": self.account.notes,
            },
            "searched": self.searched,
            "urls": self.urls,
            "fetched": self.fetched,
            "facts": [fact["id"] for fact in self.memory.facts],
            "signals": [fact["id"] for fact in self.memory.signals()],
            "prior_touch": self.prior_touch,
            "last_error": self.last_error,
        }


class DeterministicPolicy:
    """Search once, then read every page that came back, in order."""

    name = "deterministic"
    max_steps = 12

    def choose(self, state: AgentState) -> Action | None:
        if not state.searched:
            return Action(
                tool="search_company",
                args={"name": state.account.name},
                rationale=f"Find which pages are indexed for {state.account.name} before reading anything.",
            )
        url = state.next_url()
        if url:
            return Action(
                tool="fetch_page",
                args={"url": url},
                rationale=f"Read {url} and pull the citable facts out of it.",
            )
        return None


class LLMPolicy:
    """Asks an OpenAI-compatible chat endpoint which tool to call next.

    Costs are computed from the usage block the API returns, against the rate
    table you pass in. With no key configured the policy is not used at all, so
    nothing here runs during the demo or the eval suite.
    """

    name = "llm"

    def __init__(
        self,
        registry: Any,
        *,
        model: str = "gpt-4o-mini",
        endpoint: str | None = None,
        api_key: str | None = None,
        input_cost_per_1k: float = 0.00015,
        output_cost_per_1k: float = 0.0006,
        timeout: float = 30.0,
        max_steps: int = 12,
    ) -> None:
        self.registry = registry
        self.model = model
        self.endpoint = endpoint or os.environ.get("SDR_LLM_ENDPOINT", "https://api.openai.com/v1/chat/completions")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.input_cost_per_1k = input_cost_per_1k
        self.output_cost_per_1k = output_cost_per_1k
        self.timeout = timeout
        self.max_steps = max_steps

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def choose(self, state: AgentState) -> Action | None:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are choosing the next tool call for an outreach research agent. "
                        "Reply with JSON: {\"tool\": name, \"args\": {...}, \"rationale\": one sentence} "
                        "or {\"done\": true, \"rationale\": ...} when the research is finished. "
                        "Use only the tools listed."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"tools": self.registry.manifest(), "state": state.summary()}, sort_keys=True
                    ),
                },
            ],
        }
        body = json.dumps(payload).encode()
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode())
        except urllib.error.HTTPError as error:
            raise PolicyError(f"model endpoint returned HTTP {error.code}") from None
        except (urllib.error.URLError, TimeoutError) as error:
            raise PolicyError(f"model endpoint unreachable: {error}") from None
        except json.JSONDecodeError as error:
            raise PolicyError(f"model endpoint returned non-JSON: {error}") from None

        usage = raw.get("usage") or {}
        tokens = int(usage.get("total_tokens") or 0)
        cost = (
            int(usage.get("prompt_tokens") or 0) / 1000 * self.input_cost_per_1k
            + int(usage.get("completion_tokens") or 0) / 1000 * self.output_cost_per_1k
        )

        try:
            content = raw["choices"][0]["message"]["content"]
            decision = json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise PolicyError(f"unusable model response: {error}") from None

        if decision.get("done"):
            return None
        tool = decision.get("tool")
        if not tool:
            raise PolicyError("model response had neither a tool nor done")
        args = decision.get("args") or {}
        if not isinstance(args, dict):
            raise PolicyError("model response args was not an object")
        return Action(
            tool=str(tool),
            args=args,
            rationale=str(decision.get("rationale") or "model choice"),
            tokens=tokens,
            cost_usd=round(cost, 6),
        )
