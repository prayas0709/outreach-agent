"""The model policy, tested against a local stub endpoint so no key is needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from sdr_agent.agent.policy import AgentState, LLMPolicy, PolicyError
from sdr_agent.agent.loop import Account
from sdr_agent.memory import RunMemory
from sdr_agent.tools.registry import ToolRegistry
from sdr_agent.tools.research import build_research_tools
from sdr_agent.tools.rules import build_rule_tools


class StubHandler(BaseHTTPRequestHandler):
    response: dict = {}
    status: int = 200
    seen: dict = {}

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        StubHandler.seen = json.loads(self.rfile.read(length))
        body = json.dumps(StubHandler.response).encode()
        self.send_response(StubHandler.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub():
    server = HTTPServer(("127.0.0.1", 0), StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    server.shutdown()


def build_policy(endpoint):
    registry = ToolRegistry()
    for spec in build_research_tools(object()) + build_rule_tools():
        registry.register(spec)
    return LLMPolicy(registry, endpoint=endpoint, api_key="test-key")


def state():
    account = Account(id="acct-001", name="Northwind Logistics", contact_name="Dana Whitfield",
                      contact_title="VP Sales", segment="freight")
    return AgentState(account=account, memory=RunMemory())


def completion(content, prompt_tokens=1200, completion_tokens=40):
    return {
        "choices": [{"message": {"content": json.dumps(content)}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
    }


def test_parses_a_tool_choice_and_prices_it(stub):
    StubHandler.status = 200
    StubHandler.response = completion({"tool": "search_company", "args": {"name": "Northwind Logistics"},
                                       "rationale": "find the pages first"})
    policy = build_policy(stub)
    action = policy.choose(state())
    assert action.tool == "search_company"
    assert action.args == {"name": "Northwind Logistics"}
    assert action.tokens == 1240
    assert action.cost_usd == pytest.approx(1200 / 1000 * 0.00015 + 40 / 1000 * 0.0006, abs=1e-6)
    user_payload = json.loads(StubHandler.seen["messages"][1]["content"])
    assert "tools" in user_payload and "state" in user_payload
    assert any(tool["name"] == "fetch_page" for tool in user_payload["tools"])


def test_done_ends_the_research(stub):
    StubHandler.status = 200
    StubHandler.response = completion({"done": True, "rationale": "enough evidence"})
    assert build_policy(stub).choose(state()) is None


def test_unusable_content_raises_policy_error(stub):
    StubHandler.status = 200
    StubHandler.response = {"choices": [{"message": {"content": "not json"}}], "usage": {}}
    with pytest.raises(PolicyError):
        build_policy(stub).choose(state())


def test_http_error_raises_policy_error(stub):
    StubHandler.status = 500
    StubHandler.response = {"error": "boom"}
    with pytest.raises(PolicyError):
        build_policy(stub).choose(state())


def test_missing_key_means_not_available(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    registry = ToolRegistry()
    assert LLMPolicy(registry).available is False
