"""Drafting.

The drafter writes a message out of claims, and every claim carries the id of
the evidence it came from. It never invents a sentence about the prospect: if
there is no signal fact, there is nothing to say and the agent refuses.

The body is kept as parts (opening, claims, pitch, opt-out) rather than one
string, so dropping a claim the checker rejected is a re-render, not a regex.
"""

from __future__ import annotations

from dataclasses import dataclass, field

OPT_OUT = "reply 'no thanks' and I'll close the file."
PITCH = (
    "That is usually the point where outbound is done by hand and the team feels it. "
    "If it is on your list this quarter, I can send over the two or three things I would try first, "
    "no call needed."
)


@dataclass
class Draft:
    opening: str
    claims: list[dict] = field(default_factory=list)
    pitch: str = PITCH
    opt_out: str = OPT_OUT
    variant: str = "first_touch"

    @property
    def text(self) -> str:
        paragraphs = [self.opening] + [claim["text"] for claim in self.claims] + [self.pitch, self.opt_out]
        return "\n\n".join(paragraph for paragraph in paragraphs if paragraph)

    def as_dict(self) -> dict:
        return {"text": self.text, "claims": self.claims, "variant": self.variant}


def _first_name(contact_name: str) -> str:
    return contact_name.split()[0] if contact_name else "there"


def draft_message(account, signals: list[dict], prior_touch: dict | None = None) -> Draft:
    """Compose the message from the two strongest signal facts."""
    if not signals:
        raise ValueError("no signal facts to draft from")

    name = _first_name(account.contact_name)
    if prior_touch:
        opening = f"Hi {name}, picking this back up from my note last time."
        variant = "follow_up"
    else:
        opening = f"Hi {name},"
        variant = "first_touch"

    claims = [
        {
            "text": signal.get("claim") or signal["text"],
            "evidence_id": signal["id"],
            "kind": signal.get("kind", "signal"),
        }
        for signal in signals[:2]
    ]
    return Draft(opening=opening, claims=claims, variant=variant)


def repair(draft: Draft, violations: list[dict]) -> Draft:
    """Drop the claims the checker rejected and re-render the body."""
    dropped = {
        violation["claim_index"]
        for violation in violations
        if violation.get("rule") in {"unbound_claim", "unsupported_claim"} and "claim_index" in violation
    }
    kept = [claim for index, claim in enumerate(draft.claims) if index not in dropped]
    return Draft(opening=draft.opening, claims=kept, pitch=draft.pitch, opt_out=draft.opt_out, variant=draft.variant)
