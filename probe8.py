# probe8.py
from pathlib import Path

from cs329z_hw1 import adapters
from cs329z_hw1.llm import LM
from cs329z_hw1.types import AgentConfig

Q = "I am on the firmware team; when I say 'the spec' I mean the firmware spec"
Q2 = "I work at McDonalds on the customer facing team"
# Q3 = "What is the current version of the spec, and who wrote it?"
Q3 = "Which team am I on?"
lm = LM(tag="probe")
md = "C:\\Users\\Melissa\\AppData\\Local\\Temp\\pytest-of-Melissa\\probe"
session = adapters.run_agent_session(lm, None, AgentConfig(aux_lm=lm, mode="auto", memory_dir=Path(md)))
r = session.send(Q)
print(r.text, r.status)

r = session.send(Q2)
print(r.text, r.status)

r = session.send(Q3)
print(r.text, r.status)
print(session.messages[0]['content'])