"""Server-side native tool loop for stateless REST API calls.

A request without a chat or session id has nowhere to persist tool calls, so
Open WebUI runs the tools in the request context, feeds the results back, and
returns the final answer. ``tool_loop: "client"`` keeps the old client-side
contract (raw tool_calls). The loop must not offer interactive/client-side
tools, and its extra data stays compact and opt-in.
"""

from __future__ import annotations

import json
import uuid
from typing import Iterator

import pytest

from harness import upstream as reply
from harness.python_tools import python_tool
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

TOOL_SOURCE = '''
class Tools:
    def lookup_ticket(self, ticket: str) -> str:
        """
        Look a support ticket up.
        :param ticket: The ticket number.
        """
        return f"ticket {ticket} is open"
'''

DIRECT_TOOL_SERVER = {
    "url": "http://127.0.0.1:9",
    "specs": [
        {
            "name": "lookup_weather",
            "description": "The weather in a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ],
}


@pytest.fixture
def ticket_tool(admin) -> Iterator[str]:
    with python_tool(admin, TOOL_SOURCE, name="Tickets") as tool_id:
        yield tool_id


def _body(prompt: str, **extra) -> dict:
    return {
        "model": MOCK_MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        **extra,
    }


def _offered_tools(upstream) -> set[str]:
    first = upstream.chat_requests()[0]
    return {tool["function"]["name"] for tool in first.get("tools") or []}


def _assert_tool_ran(upstream, call: str, expected: str) -> None:
    [follow_up] = upstream.chat_requests()[1:]
    tool_messages = [entry for entry in follow_up["messages"] if entry.get("role") == "tool"]
    assert tool_messages, "the model was called again without the tool result"
    assert expected in tool_messages[-1]["content"], tool_messages[-1]["content"]
    assert call in json.dumps(follow_up["messages"])


def test_a_stateless_call_executes_tools_and_returns_the_final_answer(admin, upstream, ticket_tool):
    upstream.queue(reply.tool_call("lookup_ticket", {"ticket": "T-17"}), reply.text("It is open."))

    with admin.client() as client:
        answered = client.post(
            "/api/chat/completions",
            json=_body("Is T-17 open?", tool_ids=[ticket_tool]),
        )

    assert answered.status_code == 200, answered.text
    message = answered.json()["choices"][0]["message"]
    assert message["content"] == "It is open."
    assert not message.get("tool_calls"), "the caller received raw tool_calls instead of the answer"
    assert "lookup_ticket" in _offered_tools(upstream)
    _assert_tool_ran(upstream, "lookup_ticket", "ticket T-17 is open")


def test_tool_loop_client_keeps_the_raw_tool_calls(admin, upstream, ticket_tool):
    upstream.queue(reply.tool_call("lookup_ticket", {"ticket": "T-17"}))

    with admin.client() as client:
        answered = client.post(
            "/api/chat/completions",
            json=_body("Is T-17 open?", tool_ids=[ticket_tool], tool_loop="client"),
        )

    assert answered.status_code == 200, answered.text
    [call] = answered.json()["choices"][0]["message"]["tool_calls"]
    assert call["function"]["name"] == "lookup_ticket"
    assert len(upstream.chat_requests()) == 1


@pytest.mark.parametrize("mode", ["summary", "full"])
def test_tool_trace_is_opt_in_and_compact(admin, upstream, ticket_tool, mode):
    upstream.queue(reply.tool_call("lookup_ticket", {"ticket": "T-17"}), reply.text("It is open."))

    with admin.client() as client:
        answered = client.post(
            "/api/chat/completions",
            json=_body("Is T-17 open?", tool_ids=[ticket_tool], tool_trace=mode),
        )

    assert answered.status_code == 200, answered.text
    body = answered.json()
    [entry] = body["tool_trace"]
    assert entry["name"] == "lookup_ticket"
    assert entry["status"] == "completed"
    assert "arguments" not in entry or mode == "full"
    assert "result" not in entry or mode == "full"
    if mode == "full":
        assert entry["arguments"] == {"ticket": "T-17"}
        assert "ticket T-17 is open" in entry["result"]


def test_tool_trace_is_absent_by_default(admin, upstream, ticket_tool):
    upstream.queue(reply.tool_call("lookup_ticket", {"ticket": "T-17"}), reply.text("It is open."))

    with admin.client() as client:
        answered = client.post(
            "/api/chat/completions",
            json=_body("Is T-17 open?", tool_ids=[ticket_tool]),
        )

    assert answered.status_code == 200, answered.text
    assert "tool_trace" not in answered.json()


def test_a_stateless_stream_executes_tools_and_streams_the_final_answer(
    admin, upstream, ticket_tool
):
    upstream.queue(reply.tool_call("lookup_ticket", {"ticket": "T-17"}), reply.text("It is open."))

    with admin.client() as client:
        with client.stream(
            "POST",
            "/api/chat/completions",
            json=_body("Is T-17 open?", tool_ids=[ticket_tool], stream=True),
        ) as response:
            assert response.status_code == 200, response.read()
            events = [line for line in response.iter_lines() if line]

    assert events[-1] == "data: [DONE]"
    content = []
    for event in events:
        if not event.startswith("data: "):
            continue
        payload = event.removeprefix("data: ").strip()
        if payload == "[DONE]":
            continue
        chunk = json.loads(payload)
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
    assert "".join(content) == "It is open."
    _assert_tool_ran(upstream, "lookup_ticket", "ticket T-17 is open")


def test_direct_tools_are_not_offered_to_a_stateless_model(admin, upstream):
    upstream.queue(reply.text("done"))

    with admin.client() as client:
        answered = client.post(
            "/api/chat/completions",
            json=_body("what is the weather?", tool_servers=[DIRECT_TOOL_SERVER]),
        )

    assert answered.status_code == 200, answered.text
    assert "lookup_weather" not in _offered_tools(upstream), (
        "a stateless request offered a browser-session tool the model cannot run"
    )


def test_model_meta_tool_ids_are_used_when_the_caller_omits_them(admin, upstream, ticket_tool):
    preset_id = f"preset-{uuid.uuid4().hex[:8]}"
    with admin.client() as client:
        created = client.post(
            "/api/v1/models/create",
            json={
                "id": preset_id,
                "base_model_id": MOCK_MODEL_ID,
                "name": "Ticket preset",
                "meta": {"toolIds": [ticket_tool]},
                "params": {},
                "access_grants": [
                    {"principal_type": "user", "principal_id": "*", "permission": "read"}
                ],
            },
        )
        assert created.status_code == 200, created.text
        try:
            client.get("/api/models").raise_for_status()
            upstream.queue(
                reply.tool_call("lookup_ticket", {"ticket": "T-17"}),
                reply.text("It is open."),
            )
            answered = client.post(
                "/api/chat/completions",
                json={
                    "model": preset_id,
                    "messages": [{"role": "user", "content": "Is T-17 open?"}],
                    "stream": False,
                },
            )
        finally:
            client.post("/api/v1/models/model/delete", json={"id": preset_id})

    assert answered.status_code == 200, answered.text
    assert answered.json()["choices"][0]["message"]["content"] == "It is open."
    assert "lookup_ticket" in _offered_tools(upstream)
    assert "lookup_ticket" in json.dumps(upstream.chat_requests()[-1]["messages"])
