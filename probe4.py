# probe4.py
from cs329z_hw1 import adapters
from cs329z_hw1.llm import LM
from cs329z_hw1.types import AgentConfig
from tests.test_search_docs import LIVE_MAX_TURNS

QUESTIONS = [
    "How many emails in the archive have a `date` in June 2001? Dates are UTC; use the first seven characters of the `date` field.",
    "Which address appears most often in the `from` field of emails dated in August 2001 (UTC dates)? Give the full address.",
    "How many emails dated in August 2001 (UTC dates) have `from` equal to d..steffes@enron.com?",
    "How many emails in the archive mention Thistledown? Count an email if the word appears in its subject or body, ignoring case.",
    "How many emails in the archive have an empty `subject` (the empty string)?",
    "On which calendar day (UTC, from the `date` field) were the most emails sent? Answer with the date.",
    "How many distinct addresses appear in the `from` field across the whole archive?",
    "How many emails in the archive have a `reply_to` that is not null?",
]
lm = LM(cache=False, tag="probe4")
s = adapters.run_agent_session(lm, None, AgentConfig(aux_lm=lm))
print(s.messages[0]["content"])
no_call = 0
for q in QUESTIONS:
    s = adapters.run_agent_session(lm, None, AgentConfig(aux_lm=lm))
    r = s.send(q)
    called = any(e["type"] == "tool_call" for e in r.transcript)
    no_call += not called

    if not called:
        print("NO CALL:", r.status, "|", q[:45])
        for e in r.transcript:
            if e["type"] in ("assistant", "error"):
                print("   ", e["type"], repr(e["content"][:100]))
print(f"{no_call} of {len(QUESTIONS)} first replies had no tool call")

    