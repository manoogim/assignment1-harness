
from enum import StrEnum
from typing import NamedTuple, TypedDict

from cs329z_hw1.pipelines.pacer import PACER
from cs329z_hw1.pipelines.pipeline2.terminal import clip
from cs329z_hw1.tokens import count_tokens
from cs329z_hw1.types import Message

BRIEFING_FRACTION = 0.35         # the user's earlier words in the briefing may take up to this much
EXCERPT_ENTRY_TOKENS = 150       # tier 2: each message shown to the notes model is clipped to this size
EXCERPT_TOTAL_TOKENS = 6000      # tier 2: the whole excerpt is clipped to this size
BRIEFING_USER_TOKEN_STEPS = (200, 100, 50, 25)   # briefing: clip each user message to these sizes in turn until it fits
NOTES_MIN_WORDS, NOTES_MAX_WORDS = 100, 200      # asked of the notes model

SHORTENED_MARKER = "\n[shortened]"
NONE_TEXT = "(none)"

NOTES_PROMPT = f"""You keep working notes for an AI assistant whose conversation is being shortened.
You get EXISTING NOTES (possibly empty) and a NEW EXCERPT that is about to be removed from the conversation.
Return the updated notes: keep what still matters from the existing notes and add what matters from the excerpt.
The user's own messages are kept separately, so do not repeat them.

Use these sections:

WORK DONE: every tool the assistant called, in order: the tool, its key arguments (query, doc_id, email_id, command) 
and what came back (the count, the top hit, the fact found, any file the output was saved to).

STATE: what the assistant knows now, any answer already found, and what is still missing.

NAMES: every email id, doc id, file name, person, date, project and other identifier it may need again.

Aim for {NOTES_MIN_WORDS}-{NOTES_MAX_WORDS} words total."""

class EntryKind(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    RESULT = "result"           # tool result
    FEEDBACK = "feedback"   # error feedback
    BRIEFING = "briefing"


class Entry(NamedTuple):
    kind: EntryKind
    msg: Message

    def keep_me(self):
        answer = self.kind in (EntryKind.USER, EntryKind.BRIEFING)
        return answer
 
class Memory(TypedDict):
    users: list[str]
    work: str

def shorten(text: str, limit: int) -> str:
    shown, _, _ = clip(text, limit)
    if shown != text:
        shown += SHORTENED_MARKER
    return shown



def render(entries: list[Entry], limit=EXCERPT_ENTRY_TOKENS) -> str:
    text = "\n".join(f"[{e.kind}] {shorten(e.msg['content'], limit)}" for e in entries)
    return shorten(text, EXCERPT_TOTAL_TOKENS)

def make_briefing(users: list, work: str, budget: int) -> str:
    for limit in (200, 100, 50, 25):
        listing = "\n".join(f"{i}. {shorten(u, limit)}" for i, u in enumerate(users, 1)) or NONE_TEXT
        text = ("[The earlier part of this conversation was compacted to fit the context.]\n"
                "What the user said earlier, oldest first, word for word:\n" + listing + "\n\n"
                "Notes on the work done so far (written by an assistant; may be incomplete, so call "
                "the tools again if you need a fact that is missing):\n" + (work or NONE_TEXT))
        if count_tokens(text) <= BRIEFING_FRACTION * budget:
            break
    return text

def tier_2_summarize(aux_lm, memory: Memory, prior_entries: list[Entry], budget: int ):
    """
    Take all entries up to 'start' except current and 0th (which is the system prompt), skipping 'user' and 'briefing
    """
    gone = [e for i, e in enumerate(prior_entries) if (0 < i) and (not e.keep_me())]
    if gone:
        excerpt = render(gone)
        content = f"EXISTING NOTES:\n{memory['work'] or NONE_TEXT}\n\nNEW EXCERPT:\n{excerpt}"
        msgs = [
                {"role": "system", "content": NOTES_PROMPT},
                {"role": "user", "content": content}
                ]
        answer = PACER.call_model(aux_lm, msgs).strip()
        brief = make_briefing(memory["users"][:-1], memory["work"], budget)
        briefing_entry = Entry(EntryKind.BRIEFING, {"role": "user", "content": brief})
    else:
        answer = ''
        briefing_entry = ()
    return answer, briefing_entry
