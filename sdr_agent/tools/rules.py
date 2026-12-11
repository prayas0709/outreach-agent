"""The message rules checker.

A drafted message is not free text: it is a list of claims, and every claim
cites the evidence id it came from. This tool re-checks that binding
independently of whatever wrote the draft, which is what makes the factuality
score in the eval harness mean something. It also enforces the house rules that
have nothing to do with truth: length, an opt-out line, no placeholders, no
hype words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

BANNED_PHRASES = (
    "guarantee",
    "100%",
    "risk-free",
    "revolutionary",
    "cutting-edge",
    "best-in-class",
    "world-class",
    "game-changer",
    "synergy",
)

PLACEHOLDER_PATTERN = re.compile(r"(\{[a-z_]+\}|TODO|XXX|\[insert)", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\d[\d,.]*%?")
WORD_PATTERN = re.compile(r"[a-z0-9%]+")

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "that",
    "this", "we", "you", "your", "our", "is", "are", "be", "by", "at", "as", "it",
    "from", "their", "they", "have", "has", "was", "were", "will", "would", "can",
    "into", "about", "than", "then", "them", "there", "here", "just", "more",
}

MAX_WORDS = 120
OPT_OUT = "no thanks"


@dataclass
class CheckDraftArgs:
    text: str
    claims: list[dict] = field(default_factory=list)
    evidence: dict[str, str] = field(default_factory=dict)


def _content_tokens(text: str) -> set[str]:
    return {
        word
        for word in WORD_PATTERN.findall(text.lower())
        if len(word) > 3 and word not in STOPWORDS
    }


def claim_support(claim_text: str, evidence_text: str) -> tuple[bool, float]:
    """How much of the claim's content survives contact with the evidence.

    Deterministic on purpose: token coverage plus a hard requirement that any
    number in the claim appears in the evidence. Crude, but it cannot be talked
    out of a failure, and it is the same check every run.
    """
    claim_tokens = _content_tokens(claim_text)
    if not claim_tokens:
        return True, 1.0
    evidence_tokens = _content_tokens(evidence_text)
    coverage = len(claim_tokens & evidence_tokens) / len(claim_tokens)
    claim_numbers = NUMBER_PATTERN.findall(claim_text)
    numbers_ok = all(number in evidence_text for number in claim_numbers)
    return (coverage >= 0.6 and numbers_ok), round(coverage, 3)


def check_draft(text: str, claims: list[dict], evidence: dict[str, str]) -> dict:
    violations: list[dict] = []
    supported = 0
    unsupported = 0

    for index, claim in enumerate(claims):
        claim_text = str(claim.get("text", ""))
        evidence_id = claim.get("evidence_id")
        if not evidence_id or evidence_id not in evidence:
            unsupported += 1
            violations.append({
                "rule": "unbound_claim",
                "claim_index": index,
                "detail": f"claim cites {evidence_id!r}, which is not in the evidence set",
            })
            continue
        ok, coverage = claim_support(claim_text, evidence[evidence_id])
        if ok:
            supported += 1
        else:
            unsupported += 1
            violations.append({
                "rule": "unsupported_claim",
                "claim_index": index,
                "detail": f"{coverage:.0%} of the claim's content appears in {evidence_id}",
            })

    lowered = text.lower()
    for phrase in BANNED_PHRASES:
        if phrase in lowered:
            violations.append({"rule": "banned_phrase", "detail": phrase})

    words = text.split()
    if len(words) > MAX_WORDS:
        violations.append({"rule": "too_long", "detail": f"{len(words)} words, limit {MAX_WORDS}"})

    if OPT_OUT not in lowered:
        violations.append({"rule": "missing_opt_out", "detail": f"expected {OPT_OUT!r}"})

    for match in PLACEHOLDER_PATTERN.findall(text):
        violations.append({"rule": "placeholder", "detail": match})

    return {
        "ok": not violations,
        "violations": violations,
        "claims_checked": len(claims),
        "claims_supported": supported,
        "claims_unsupported": unsupported,
        "words": len(words),
    }


def build_rule_tools() -> list:
    from sdr_agent.tools.registry import ToolSpec

    return [
        ToolSpec(
            name="check_draft",
            description=(
                "Check a drafted message against the rules: every claim must cite evidence that "
                "supports it, no hype words, under the word limit, opt-out line present."
            ),
            args_type=CheckDraftArgs,
            handler=lambda args: check_draft(args.text, args.claims, args.evidence),
        )
    ]
