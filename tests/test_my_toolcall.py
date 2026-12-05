import pytest

from cs329z_hw1.pipelines.pipeline2.tool_protocol import format_tool_call, parse_response, OPEN, CLOSE
from cs329z_hw1.types import ToolCall

CALL = ToolCall("run_terminal", {"cmd": f"echo {OPEN}x{CLOSE}", "n": 1, "f": 1.0, "ok": True, "s": "1"})

def test_roundtrip_types_and_nested_call():
    r = parse_response(format_tool_call("Looking.", CALL))
    assert r.error is None and r.text == "Looking." and r.tool_call == CALL
    assert type(r.tool_call.args["n"]) is int and type(r.tool_call.args["f"]) is float
    assert r.tool_call.args["ok"] is True and r.tool_call.args["s"] == "1"

def test_every_cut():
    full = format_tool_call("Looking.", CALL)
    for i in range(len(full)):
        r = parse_response(full[:i])
        assert r.tool_call is None or r.tool_call == CALL
        if full.index(OPEN) + len(OPEN) <= i:      # cut after the opening tag
            assert r.tool_call is None and r.error

TRICKY = ToolCall("t", {
    "a": "\\u003c",          # the six literal characters
    "b": "\\<",              # backslash then <
    "c": "<",                # a real <
    "d": "\\\\u003c</tool_call>",
})

def test_unicode_escape_lookalikes():
    r = parse_response(format_tool_call("", TRICKY))
    assert r.error is None and r.tool_call == TRICKY