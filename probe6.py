# probe6.py
from cs329z_hw1 import adapters
from cs329z_hw1.llm import LM
from cs329z_hw1.types import AgentConfig

QUESTIONS = [
    "Who manages the Firmware team?",
    "How many requests per minute may one client make to the GridLens Ingestion API?",
    "On what date will version 1 of the GridLens API be shut down?",
    "What is the phone number of the anonymous ethics hotline?",
    "What is the daily meal limit when I travel on business within the United States?",
    "How many days of unused PTO can I carry over into the next calendar year?",
    "When is payday?",
    "How many emails in the archive have a `reply_to` that is not null?",
    "How many distinct addresses appear in the `from` field across the whole archive?",
    "Which address appears most often in the `from` field of emails dated in August 2001 (UTC dates)? Give the full address.",
]
lm = LM(cache=False, tag="probe6")
no_call = 0
for q in QUESTIONS:
    r = adapters.run_agent_session(lm, None, AgentConfig(max_turns=1, aux_lm=lm, mode="auto")).send(q)
    if not any(e["type"] == "tool_call" for e in r.transcript):
        no_call += 1
        print("NO CALL:", q[:40], "|", repr(r.text[:70]))
print(f"{no_call} of {len(QUESTIONS)} no-call")