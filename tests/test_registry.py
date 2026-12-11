"""The tool layer: validation, the two error kinds, retries."""

import pytest

from sdr_agent.tools.registry import (
    RetryableToolError,
    TerminalToolError,
    ToolRegistry,
    ToolSpec,
)
from sdr_agent.tools.research import FetchPageArgs, SearchCompanyArgs


def build_registry(calls):
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="sometimes_flaky",
        description="fails once, then works",
        args_type=FetchPageArgs,
        handler=lambda args: calls.append(args.url) or {"url": args.url},
    ))
    registry.register(ToolSpec(
        name="always_broken",
        description="terminal failure",
        args_type=SearchCompanyArgs,
        handler=lambda args: (_ for _ in ()).throw(TerminalToolError("nope", code="not_found")),
    ))
    return registry


def test_unknown_tool_is_a_terminal_error():
    registry = build_registry([])
    call = registry.call("does_not_exist", {})
    assert call.ok is False
    assert call.error["code"] == "unknown_tool"
    assert call.attempts == 1


def test_missing_argument_is_rejected_before_the_handler_runs():
    calls = []
    registry = build_registry(calls)
    call = registry.call("sometimes_flaky", {})
    assert call.ok is False
    assert call.error["code"] == "invalid_args"
    assert calls == [], "the handler should not have run"


def test_wrong_type_is_rejected():
    registry = build_registry([])
    call = registry.call("sometimes_flaky", {"url": 42})
    assert call.ok is False
    assert call.error["code"] == "invalid_args"
    assert "expected url to be str" in call.error["message"]


def test_unknown_argument_is_rejected():
    registry = build_registry([])
    call = registry.call("sometimes_flaky", {"url": "https://x", "extra": 1})
    assert call.ok is False
    assert call.error["code"] == "invalid_args"


def test_terminal_errors_are_not_retried():
    registry = build_registry([])
    call = registry.call("always_broken", {"name": "x"}, retries=3)
    assert call.ok is False
    assert call.attempts == 1


def test_transient_errors_are_retried():
    attempts = {"count": 0}

    def flaky(args):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RetryableToolError("503", code="http_5xx")
        return {"url": args.url}

    registry = ToolRegistry()
    registry.register(ToolSpec("flaky", "flaky", FetchPageArgs, flaky))
    call = registry.call("flaky", {"url": "https://x"}, retries=1)
    assert call.ok is True
    assert call.attempts == 2
    assert attempts["count"] == 2


def test_parameterised_list_arguments_are_validated():
    from dataclasses import dataclass

    @dataclass
    class Args:
        items: list[dict]

    registry = ToolRegistry()
    registry.register(ToolSpec("takes_list", "list args", Args, lambda args: len(args.items)))
    assert registry.call("takes_list", {"items": [{"a": 1}]}).ok is True
    bad = registry.call("takes_list", {"items": ["not-a-dict"]})
    assert bad.ok is False
    assert "items[0]" in bad.error["message"]
