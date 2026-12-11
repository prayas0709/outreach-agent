"""Typed tool layer.

Every tool declares a dataclass for its arguments. The registry validates the
arguments before the handler runs, so a bad call is a typed error the agent can
reason about instead of a stack trace, and every call comes back as a ToolCall
record with its latency and attempt count for the trace.

Failures are split in two, because the agent treats them differently:

* RetryableToolError - the call may succeed if repeated (timeout, 503). The
  registry retries up to the policy's budget.
* TerminalToolError  - repeating it cannot help (unknown tool, missing page,
  invalid arguments). The agent records it and moves on.
"""

from __future__ import annotations

import time
import typing
from dataclasses import MISSING, dataclass, fields


class ToolError(Exception):
    """Base class for tool failures the agent is allowed to see."""

    code = "tool_error"
    retryable = False

    def __init__(self, message: str, *, code: str | None = None, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        self.hint = hint

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "hint": self.hint,
        }


class RetryableToolError(ToolError):
    code = "transient"
    retryable = True


class TerminalToolError(ToolError):
    code = "terminal"
    retryable = False


@dataclass
class ToolCall:
    """The record of one tool invocation, success or failure."""

    name: str
    args: dict
    ok: bool
    attempts: int
    latency_ms: float
    value: typing.Any = None
    error: dict | None = None


@dataclass
class ToolSpec:
    """A tool's name, its argument dataclass, and the function that runs it."""

    name: str
    description: str
    args_type: type
    handler: typing.Callable[[typing.Any], typing.Any]

    def arg_schema(self) -> dict:
        hints = typing.get_type_hints(self.args_type)
        schema: dict[str, dict] = {}
        for field in fields(self.args_type):
            required = field.default is MISSING and field.default_factory is MISSING
            schema[field.name] = {
                "type": getattr(hints.get(field.name, str), "__name__", str(hints.get(field.name, str))),
                "required": required,
            }
        return schema

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "args": self.arg_schema(),
        }


class ToolRegistry:
    """Holds the tools and runs them with validation, retries and timing."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool: {spec.name}")
        self._tools[spec.name] = spec

    def tool(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise TerminalToolError(f"no tool named {name!r}", code="unknown_tool") from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def manifest(self) -> list[dict]:
        """What a model would be shown: names, descriptions, argument types."""
        return [self._tools[name].as_dict() for name in self.names()]

    def call(self, name: str, args: dict, *, retries: int = 1) -> ToolCall:
        # An unknown tool comes back as a failed call rather than an exception:
        # a model-chosen name is data, and the run should record it and continue.
        try:
            spec = self.tool(name)
        except ToolError as error:
            return ToolCall(
                name=name,
                args=dict(args),
                ok=False,
                attempts=1,
                latency_ms=0.0,
                error=error.as_dict(),
            )
        attempts = 0
        started = time.perf_counter()
        last_error: ToolError | None = None

        while attempts <= retries:
            attempts += 1
            try:
                typed = self._validate(spec, args)
                value = spec.handler(typed)
            except ToolError as error:
                last_error = error
                if not error.retryable:
                    break
                continue
            except TypeError as error:  # handler got arguments it cannot use
                last_error = TerminalToolError(str(error), code="invalid_args")
                break
            else:
                return ToolCall(
                    name=name,
                    args=dict(args),
                    ok=True,
                    attempts=attempts,
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    value=value,
                )

        assert last_error is not None
        return ToolCall(
            name=name,
            args=dict(args),
            ok=False,
            attempts=attempts,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            error=last_error.as_dict(),
        )

    @staticmethod
    def _validate(spec: ToolSpec, args: dict) -> typing.Any:
        hints = typing.get_type_hints(spec.args_type)
        known = {field.name: field for field in fields(spec.args_type)}
        unknown = set(args) - set(known)
        if unknown:
            raise TerminalToolError(
                f"{spec.name} got unknown arguments: {sorted(unknown)}",
                code="invalid_args",
                hint=f"accepted: {sorted(known)}",
            )
        for name, expected in hints.items():
            if name not in args:
                if known[name].default is MISSING and known[name].default_factory is MISSING:
                    raise TerminalToolError(
                        f"{spec.name} is missing required argument {name!r}",
                        code="invalid_args",
                    )
                continue
            value = args[name]
            if expected is float and isinstance(value, int) and not isinstance(value, bool):
                continue
            origin = typing.get_origin(expected)
            if origin is not None:  # list[dict] and friends
                if not isinstance(value, origin):
                    raise TerminalToolError(
                        f"{spec.name} expected {name} to be {origin.__name__}, got {type(value).__name__}",
                        code="invalid_args",
                    )
                item_types = [arg for arg in typing.get_args(expected) if isinstance(arg, type)]
                if origin is list and item_types:
                    for index, item in enumerate(value):
                        if not isinstance(item, item_types[0]):
                            raise TerminalToolError(
                                f"{spec.name} expected {name}[{index}] to be {item_types[0].__name__}, "
                                f"got {type(item).__name__}",
                                code="invalid_args",
                            )
                continue
            if not isinstance(value, expected):
                raise TerminalToolError(
                    f"{spec.name} expected {name} to be {getattr(expected, '__name__', expected)}, "
                    f"got {type(value).__name__}",
                    code="invalid_args",
                )
        return spec.args_type(**args)
