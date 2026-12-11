"""The rules checker: what it catches and what it lets through."""

from sdr_agent.tools.rules import check_draft, claim_support

EVIDENCE = {"ev-1": "Our four-person sales team still prospects by hand."}


def test_a_supported_claim_passes():
    result = check_draft(
        "Hi Sam,\n\nYour sales team still prospects by hand.\n\nreply 'no thanks' and I'll close the file.",
        [{"text": "Your sales team still prospects by hand.", "evidence_id": "ev-1"}],
        EVIDENCE,
    )
    assert result["ok"] is True
    assert result["claims_supported"] == 1


def test_a_claim_without_evidence_is_unbound():
    result = check_draft(
        "Hi Sam,\n\nYou are hiring 40 reps.\n\nreply 'no thanks' and I'll close the file.",
        [{"text": "You are hiring 40 reps.", "evidence_id": None}],
        EVIDENCE,
    )
    assert result["ok"] is False
    assert result["violations"][0]["rule"] == "unbound_claim"


def test_a_number_that_is_not_in_the_evidence_fails():
    ok, coverage = claim_support("You have a 5-person sales team.", EVIDENCE["ev-1"])
    assert ok is False
    assert coverage > 0.6, "coverage alone would have passed it; the number check is what caught it"

    result = check_draft(
        "Hi Sam,\n\nYou have a 5-person sales team.\n\nreply 'no thanks' and I'll close the file.",
        [{"text": "You have a 5-person sales team.", "evidence_id": "ev-1"}],
        EVIDENCE,
    )
    assert result["claims_unsupported"] == 1


def test_hype_words_are_rejected():
    result = check_draft(
        "Hi Sam,\n\nWe guarantee results.\n\nreply 'no thanks' and I'll close the file.",
        [],
        EVIDENCE,
    )
    assert any(v["rule"] == "banned_phrase" for v in result["violations"])


def test_missing_opt_out_is_rejected():
    result = check_draft("Hi Sam,\n\nShort note.", [], EVIDENCE)
    assert any(v["rule"] == "missing_opt_out" for v in result["violations"])


def test_long_messages_are_rejected():
    result = check_draft("word " * 130 + "reply 'no thanks'", [], EVIDENCE)
    assert any(v["rule"] == "too_long" for v in result["violations"])


def test_placeholders_are_rejected():
    result = check_draft("Hi {first_name},\n\nreply 'no thanks'", [], EVIDENCE)
    assert any(v["rule"] == "placeholder" for v in result["violations"])
