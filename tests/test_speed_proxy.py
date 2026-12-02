"""scripts/speed_proxy.py (no GPU, no server): other clients' thinking signals become the
server's `reasoning_effort`, and nothing of a request but those fields reaches the log."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import speed_proxy  # noqa: E402

SECRET = "the prompt nobody should log"


def _run(**fields):
    body = {"model": "local", "messages": [{"role": "user", "content": SECRET}], **fields}
    log = speed_proxy.thinking_effort(body)
    return body, log


@pytest.mark.parametrize("fields, word", [
    ({"reasoning": {"enabled": True, "effort": "high"}}, "high"),
    ({"reasoning": {"effort": "XHigh"}}, "xhigh"),
    ({"reasoning": {"enabled": False}}, "none"),
    ({"reasoning": {"enabled": False, "effort": "high"}}, "none"),
    ({"thinking": {"type": "disabled"}}, "none"),
    ({"thinking": False}, "none"),
    ({"think": False}, "none"),
    ({"think": "low"}, "low"),
    ({"enable_thinking": False}, "none"),
    ({"chat_template_kwargs": {"enable_thinking": False}}, "none"),
])
def test_words(fields, word):
    body, _ = _run(**fields)
    assert body["reasoning_effort"] == word
    assert not any(name in body for name in speed_proxy.FOREIGN)


@pytest.mark.parametrize("fields", [
    {},
    {"thinking": {"type": "enabled", "budget_tokens": 4096}},
    {"reasoning": {"enabled": True, "max_tokens": 2000}},
    {"think": True},
    {"enable_thinking": True},
    {"reasoning": {"effort": "auto"}},
])
def test_on_without_an_effort_leaves_the_default(fields):
    body, (_, became) = _run(**fields)
    assert "reasoning_effort" not in body and "chat_template_kwargs" not in body
    assert not any(name in body for name in speed_proxy.FOREIGN)
    assert became == "the server's default"


@pytest.mark.parametrize("fields, number", [
    ({"reasoning_effort": 0.5}, 0.5),
    ({"reasoning_effort": "0.3"}, 0.3),
    ({"reasoning_effort": 1}, 0.99),
    ({"reasoning": {"effort": 0.25}}, 0.25),
])
def test_numbers_go_into_the_template_kwargs(fields, number):
    body, _ = _run(chat_template_kwargs={"other": 1}, **fields)
    assert "reasoning_effort" not in body  # the server's field takes words only
    assert body["chat_template_kwargs"] == {"other": 1, "reasoning_effort": number}


@pytest.mark.parametrize("fields", [
    {"reasoning_effort": "low", "reasoning": {"effort": "high"}, "thinking": False},
    {"chat_template_kwargs": {"reasoning_effort": 0.7}, "reasoning": {"effort": "high"}},
])
def test_the_servers_own_field_wins(fields):
    kwargs = dict(fields.get("chat_template_kwargs") or {})
    body, _ = _run(**fields)
    assert body.get("reasoning_effort") == fields.get("reasoning_effort")
    assert (body.get("chat_template_kwargs") or {}) == kwargs
    assert not any(name in body for name in speed_proxy.FOREIGN)


def test_an_unknown_effort_is_left_to_the_server():
    body, (_, became) = _run(reasoning_effort="enormous")
    assert body["reasoning_effort"] == "enormous" and became == "unchanged"


def test_the_log_holds_no_content():
    nested = {"effort": "high", "summary": SECRET, "note": {"effort": SECRET}}
    for fields in ({"reasoning": nested}, {"thinking": SECRET}, {"think": [SECRET]},
                   {"reasoning_effort": SECRET * 3}, {"enable_thinking": {"x": SECRET}},
                   {"chat_template_kwargs": {"reasoning_effort": SECRET * 3}}):
        body, log = _run(**fields)
        assert SECRET[:6] not in repr(log), fields
        assert body["messages"][0]["content"] == SECRET


@pytest.mark.parametrize("host, local", [
    ("127.0.0.1", True), ("localhost", True), ("::1", True), ("192.168.1.50", True),
    ("10.0.0.2", True), ("100.64.0.1", True), ("8.8.8.8", False), ("api.example.com", False),
    (None, False),
])
def test_upstream_stays_local(host, local):
    assert speed_proxy.is_local(host) is local


def _chunk(delta, finish="stop"):
    return {"id": "c1", "model": "local", "usage": {"completion_tokens": 9},
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@pytest.mark.parametrize("key", ["content", "reasoning_content", "reasoning"])
def test_the_last_tokens_come_before_the_speed_line(key):
    event = _chunk({key: " end."})
    first, line, last = speed_proxy.with_stats(event, event["choices"][0], "decode 9 tok")
    assert first["choices"][0] == {"index": 0, "delta": {key: " end."}, "finish_reason": None}
    assert line["choices"][0]["delta"]["content"] == speed_proxy.MARK + "decode 9 tok"
    assert line["choices"][0]["finish_reason"] is None
    assert last["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    assert "usage" in last and "usage" not in first and "usage" not in line
    text = "".join(e["choices"][0]["delta"].get(key, "") for e in (first, last))
    assert text == " end."  # sent once


def test_an_end_without_tokens_is_sent_as_it_came():
    event = _chunk({})
    line, last = speed_proxy.with_stats(event, event["choices"][0], "decode 9 tok")
    assert line["choices"][0]["delta"]["content"].endswith("decode 9 tok")
    assert last is event
