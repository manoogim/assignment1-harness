# probe3.py
from cs329z_hw1 import adapters
from cs329z_hw1.llm import LM
from cs329z_hw1.types import AgentConfig

Q = "How many emails in the archive have a `reply_to` that is not null?"
lm = LM(tag="probe3")
r = adapters.run_agent_session(lm, None, AgentConfig(max_turns=3, aux_lm=lm, mode="auto")).send(Q)
first = next(e["content"] for e in r.transcript if e["type"] == "assistant")
print("tc:", any(e["type"] == "tool_call" for e in r.transcript), "|", repr(first[:400]))