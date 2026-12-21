

import re
from typing import Any

from cs329z_hw1.pipelines.pipeline2.tool_protocol import render_tool_params
from cs329z_hw1.types import ToolCall, ToolResult, ToolSpec

import copy
from typing import Any

from jsonschema import Draft202012Validator

from cs329z_hw1.types import ToolResult, ToolSpec
from cs329z_hw1.user import UserIO

"""

"""
class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]):
        self.tools: dict[str, ToolSpec] = {}
        for tool in tools:
            self.tools[tool.name] = tool          # dicts keep registration order

    def schemas(self) -> list[dict]:
        schemas = [
            {"name": t.name, "description": t.description, "parameters": copy.deepcopy(t.parameters)} for t in self.tools.values()
        ]
        return schemas

    def validate(self, name: str, args: dict) -> ToolResult | None:
        spec = self.tools.get(name) if isinstance(name, str) else None
        # spec is a dict {'properties: dict, 'required': list[str]}
        if spec is None:
            msg = f"Unknown tool {name!r}. Available tools: {', '.join(self.tools)}."
            return ToolResult("unknown_tool", msg)
        try:
            errors = list(Draft202012Validator(spec.parameters).iter_errors(args))
        except Exception as ex:                    # e.g. a malformed schema
            return ToolResult("invalid_args", f"Could not check arguments for {name}: {type(ex).__name__}: {ex}")
        if errors:
            problems = []
            for e in sorted(errors, key=lambda e: [str(p) for p in e.absolute_path]):   # stable order
                where = "/".join(str(p) for p in e.absolute_path)
                problems.append(f"- {where}: {e.message}" if where else f"- {e.message}")
            reason = f"Invalid arguments for {name}:\n" + "\n".join(problems)
            reason += "\nValid parameters are:\n" + "\n".join(render_tool_params(spec.parameters))
            reason += "\n\nRetry with corrected arguments."
            return ToolResult("invalid_args", reason)
        return None

    def execute(self, name: str, args: dict) -> ToolResult:
        problem = self.validate(name, args)
        if problem is not None:
            return problem
        try:
            func = self.tools[name].fn
            exec_result = func(**args)
            return ToolResult("ok", str(exec_result))
        except Exception as ex:
            return ToolResult("tool_error", f"{type(ex).__name__}: {ex}")
 
    def gate(self, tool_call: ToolCall, usr: UserIO, mode: str, deny_rules: tuple[str,...]) -> ToolResult:

        # validity
        problem = self.validate(tool_call.name, tool_call.args)
        if problem is not None:
            return problem

        # deny rules
        if tool_call.name == 'run_terminal' and deny_rules:
            cmd = str(tool_call.args.get('cmd', ''))
            for rule in deny_rules:
                try:
                    hit = re.search(rule, cmd)
                except re.error as ex:
                    print(f'Bad rule: {ex}')
                    continue                      # skip a bad rule; don't let it disable the others
                if hit:
                    reason =  f"Blocked by deny rule {rule!r}. Do not rephrase the command to get around it; tell the user what you were trying to do."
                    return ToolResult('denied', reason)

        # approval
        spec = self.tools[tool_call.name]
        if spec.read_only or mode == 'auto':
            return ToolResult('ok', 'Exempt')

        if usr is not None:
            try:
                a = usr.approve(tool_call)
                if not a.approved:
                    reason = (a.reason or "").strip() or "no reason given"
                    msg = f"The user denied this call: {reason} Do not retry the same action; propose an alternative or ask the user for preference."
                    return ToolResult('denied', msg)
                else:
                    return ToolResult('ok','Approved')
            except Exception as ex:
                return ToolResult("tool_error", f"{type(ex).__name__}: {ex}")

        # fall-through branch , if usr is not set
        return ToolResult('ok','Approved')
         
def tool_registry(tools: list[ToolSpec]) -> Any:
    """Problem (tool_registry).

    Return your registry populated with ``tools``, in that order. The tests
    use three methods of the returned object:

        registry.schemas() -> list[dict]
        registry.validate(name: str, args: dict) -> ToolResult | None
        registry.execute(name: str, args: dict) -> ToolResult

    Rules the tests check:
    * ``schemas()`` has one dict per tool, in registration order, with
      exactly the keys "name", "description", "parameters".
    * ``validate`` returns the "unknown_tool" or "invalid_args" result that
      ``execute`` would return for the same call, or None if the call could
      run. It never calls the tool and never raises.
    * ``execute`` never raises. Unknown name: status "unknown_tool".
      ``args`` that fail the tool's ``parameters`` JSON Schema: status
      "invalid_args", and the tool's function is not called. The function
      raises: status "tool_error", and ``content`` contains
      ``str(exception)``. Otherwise the function is called once as
      ``fn(**args)``: status "ok", ``content == str(return value)``.
    * The registry keeps working after any of these outcomes.
    """
    tr = ToolRegistry(tools)
    return tr