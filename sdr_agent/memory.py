"""Two kinds of memory.

RunMemory is short term: what this run has learned, in the order it learned it.
It is what the agent reads when deciding whether it has enough evidence to
draft, and it is thrown away when the run ends.

MemoryStore is long term: one JSONL file per account, appended after every run
and read at the start of the next one. It is how the second touch on an account
knows there was a first, and how a refusal stays refused instead of being
re-attempted with the same missing evidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RunMemory:
    """Short-term working memory for one account run."""

    facts: list[dict] = field(default_factory=list)
    evidence: dict[str, str] = field(default_factory=dict)
    visited_urls: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    tool_calls: int = 0

    def remember_fact(self, fact: dict) -> None:
        if fact["id"] in self.evidence:
            return
        self.facts.append(fact)
        self.evidence[fact["id"]] = fact["text"]

    def signals(self) -> list[dict]:
        return [fact for fact in self.facts if fact.get("signal")]

    def has_enough_evidence(self, minimum: int = 1) -> bool:
        return len(self.signals()) >= minimum

    def note(self, text: str) -> None:
        self.notes.append(text)

    def as_dict(self) -> dict:
        return {
            "facts": self.facts,
            "visited_urls": self.visited_urls,
            "notes": self.notes,
            "tool_calls": self.tool_calls,
        }


class MemoryStore:
    """Long-term memory: append-only JSONL, one file per account."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, account_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in account_id)
        return self.root / f"{safe}.jsonl"

    def append(self, account_id: str, entry: dict) -> None:
        with self._path(account_id).open("a") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")

    def history(self, account_id: str) -> list[dict]:
        path = self._path(account_id)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def last_touch(self, account_id: str) -> dict | None:
        touches = [entry for entry in self.history(account_id) if entry.get("kind") == "touch"]
        return touches[-1] if touches else None

    def previous_refusal(self, account_id: str) -> dict | None:
        refusals = [entry for entry in self.history(account_id) if entry.get("kind") == "refusal"]
        return refusals[-1] if refusals else None
