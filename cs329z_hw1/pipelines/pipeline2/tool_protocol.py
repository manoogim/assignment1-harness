import json

from cs329z_hw1.types import ParsedResponse, ToolCall

INSTRUCTIONS = (
    "To use a tool, end your reply with exactly one call:\n"
    '<tool_call>{"name": "<tool name>", "args": {"<parameter>": <value>}}</tool_call>\n'
    "Rules:\n"
    "- args must be valid JSON that follows the tool's parameters: strings in double quotes "
    "(escape \" as \\\" and newlines as \\n), numbers and true/false unquoted.\n"
    "- When you need a tool, your reply is the call and nothing else: no introduction, no explanation, nothing after it.\n"
    "- When you do not need a tool, your reply is the final answer and contains no call.\n"
    "- After a call, stop. The result arrives in the next message as <tool_result name=\"...\">...</tool_result>. "
    "Then continue.\n"
    "- To answer without a tool, write plain text with no call. That ends your turn.\n"
)

KNOWN_KEYS = ['type', 'description']
def render_param(name: str, p: dict, required: list) -> str:
    typ = p.get("type", "any")
    typ = "|".join(typ) if isinstance(typ, list) else typ
    line = f"- {name} ({typ}, {'required' if name in required else ''})"
    if p.get("description"):
        line += f": {p['description']}"

    extra = {k: v for k, v in p.items() if k not in KNOWN_KEYS}
    if extra:                                      # enum, default, minimum, items, ...
        line += f"  Constraints: {json.dumps(extra)}"
    return line

def render_tool_params(spec_params): 
    props, required = spec_params.get('properties') or {}, spec_params.get('required') or []  
    lines = [render_param(param_name, param_props, required) for param_name, param_props in props.items()] or ["(no parameters)"]
    return lines
    
def render_tool(spec: dict):
    name = spec.get('name') or ''
    desc = spec.get('description') or ''
    lines = [f'###{name}', f'{desc}']
    params= spec.get('parameters') or {}    
    lines += render_tool_params(params)
    result = '\n'.join(lines)
    return result

def render_tools(schemas: list[dict]) -> str:
    """Problem (tool_protocol).

    Return the prompt text that describes the tools in ``schemas`` (the
    output of ``registry.schemas()``) and explains how to call them. The
    text must contain every tool's name and its parameter names. Live: given
    this text, the model must write a correct call for at least 18 of the 20
    requests in tests/fixtures/agent_protocol_requests.json.
    """
    result = INSTRUCTIONS + "\nTOOLS\n" + "\n\n".join(render_tool(s) for s in schemas)
    return result


def parse_response(text: str) -> ParsedResponse:
    """Problem (tool_protocol).

    Parse one model reply into ``ParsedResponse(text, tool_call, error)``.

    Rules the tests check:
    * Never raises, for any string.
    * ``text`` is the reply with the call removed, stripped of surrounding
      whitespace: parsing ``run_format_tool_call("Looking.", call)`` gives
      ``text == "Looking."``.
    * A reply with no call: ``tool_call`` is None and ``error`` is None.
    * A reply with more than one call: ``tool_call`` is None and ``error``
      is a non-empty string.
    * A formatted reply cut off at any character: ``tool_call`` is None or
      is exactly the original call, never a different one. If the cut is
      inside the arguments, ``tool_call`` is None and ``error`` is set.
    """
    try:
        if isinstance(text,str):
            return robust_parse(text)
        else:
            return robust_parse("")
        
    except Exception as ex:                        # contract: never raises
        return ParsedResponse(text="", tool_call=None, error=f"Could not parse reply: {ex}")



def robust_parse(t: str) -> ParsedResponse:
    n = t.count(OPEN)
    if n == 0:
        return ParsedResponse(t.strip(), None, None)
    if n > 1:
        return ParsedResponse(t.strip(), None, f"Found {n} tool calls. Write at most one per reply.")
    
    start = t.index(OPEN)
    body = start + len(OPEN)
    end = t.find(CLOSE, body)
    real_text = t[:start].strip()
    if end < 0:                                    # cut off before the closing tag
        return ParsedResponse(real_text, None, "Tool call is incomplete: missing " + CLOSE)
    
    try:
        obj = json.loads(t[body:end])
    except ValueError as ex:
        return ParsedResponse(real_text, None, f"Tool call is not valid JSON: {ex}")
    
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("args"), dict):
        return ParsedResponse(real_text, None, 'Tool call must be {"name": <string>, "args": <object>}.')
    
    rest = (real_text + "\n" + t[end + len(CLOSE):]).strip()
    tc = ToolCall(obj["name"], obj["args"])
    return ParsedResponse(rest, tc, None)


OPEN, CLOSE = "<tool_call>", "</tool_call>"

def format_tool_call(text: str, call: ToolCall) -> str:
    """Problem (tool_protocol), test adapter.

    Write an assistant reply containing ``text`` and ``call`` in your
    format. The ScriptedLM uses this to turn scripted tool calls into text
    your agent can parse.

    Rules the tests check:
    * ``run_parse_response(run_format_tool_call(text, call))`` has no error,
      the same ``name``, args equal to ``call.args`` with their JSON types
      (1, 1.0, true and "1" stay different), and ``text == text.strip()``.
      ``text`` and ``call.args`` may be empty.
    * An argument value may be any string, including one that contains a
      complete call in your own format.
    * ``call`` is not modified.
    """
    payload = json.dumps({"name": call.name, "args": call.args}).replace("<", "\\u003c")
    return text + OPEN + payload + CLOSE