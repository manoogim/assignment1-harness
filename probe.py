# probe.py
from cs329z_hw1 import adapters
from cs329z_hw1.llm import LM
from cs329z_hw1.types import AgentConfig

Q = "How many requests per minute may one client make to the GridLens Ingestion API?"
lm = LM(tag="probe")
session = adapters.run_agent_session(lm, None, AgentConfig(aux_lm=lm, mode="auto"))
print(repr(session.messages[0]["content"])[:200])   # shows \n as \n — for debugging only
r = session.send(Q)
calls = sum(e["type"] == "tool_call" for e in r.transcript)
print(r.status, "| tool calls:", calls, "|", r.text[:70].replace("\n", " "))