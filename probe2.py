# probe2.py
from cs329z_hw1 import adapters
from cs329z_hw1.llm import LM
from cs329z_hw1.types import AgentConfig

QUESTIONS = [
    "How many requests per minute may one client make to the GridLens Ingestion API?",
    "On what date will version 1 of the GridLens API be shut down?",
    "For how many working days does Cardinal Energy pay full salary during jury duty?",
    "What is the recovery time objective for GridLens after a regional failure?",
    "Above what amount does a single expense need approval from my department's vice president?",
    "How many days of unused PTO can I carry over into the next calendar year",
    "My laptop was stolen. What phone extension do I call to report it?",
    "How much can I spend per year on conferences and online courses for my own development"
]
lm = LM(cache=False,tag="probe2")
called = 0
for q in QUESTIONS:
    r = adapters.run_agent_session(lm, None, AgentConfig(max_turns=1, aux_lm=lm, mode="auto")).send(q)
    called += any(e["type"] == "tool_call" for e in r.transcript)
print(called, "of", len(QUESTIONS), "first replies called a tool")