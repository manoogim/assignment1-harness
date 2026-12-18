from enum import StrEnum
from typing import NamedTuple

from cs329z_hw1.llm import BudgetExceeded
from cs329z_hw1.pipelines.pacer import PACER
from cs329z_hw1.pipelines.pipeline2.terminal import clip
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import Message

NOTES_PROMPT = """You keep working notes for an AI assistant whose conversation is being shortened.
You get EXISTING NOTES (possibly empty) and a NEW EXCERPT that is about to be removed from the conversation.
Return the updated notes: keep what still matters from the existing notes and add what matters from the excerpt.
The user's own messages are kept separately, so do not repeat them.

Use these sections:

WORK DONE: every tool the assistant called, in order: the tool, its key arguments (query, doc_id, email_id, command) 
and what came back (the count, the top hit, the fact found, any file the output was saved to).

STATE: what the assistant knows now, any answer already found, and what is still missing.

NAMES: every email id, doc id, file name, person, date, project and other identifier it may need again.

Keep it under 200 words. Output only the notes."""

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
    
def shorten(text: str, limit: int) -> str:
    shown, _, _ = clip(text, limit)
    if shown != text:
        shown += "\n[shortened]"
    return shown


def size(entries: list[Entry]) -> int:
    return count_message_tokens([e.msg for e in entries])


def recent_start(entries: list[Entry], max_tokens) -> int:
    """First index of the recent window: the earliest assistant message whose tail fits max_tokens."""
    last, start = None, None
    for i in range(len(entries) - 1, 0, -1):
        if entries[i].kind == EntryKind.ASSISTANT:
            if last is None:
                last = i
            if size(entries[i:]) <= max_tokens:
                start = i
            else:
                break
    if start is not None:
        return start
    elif last is not None:
        return last
    else:
        return len(entries)


def render(entries: list[Entry], limit=150) -> str:
    text = "\n".join(f"[{e.kind}] {shorten(e.msg['content'], limit)}" for e in entries)
    short_text = shorten(text, 6000)
    return short_text


def make_briefing(users, work, budget) -> str:
    for limit in (200, 100, 50, 25):
        listing = "\n".join(f"{i}. {shorten(u, limit)}" for i, u in enumerate(users, 1)) or "(none)"
        text = ("[The earlier part of this conversation was compacted to fit the context.]\n"
                "What the user said earlier, oldest first, word for word:\n" + listing + "\n\n"
                "Notes on the work done so far (written by an assistant; may be incomplete, so call "
                "the tools again if you need a fact that is missing):\n" + (work or "(none)"))
        if count_tokens(text) <= 0.35 * budget:
            break
    return text


def is_compact_needed(entries: list[Entry], budget: int, high = 0.85):
    answer = size(entries) > high * budget
    return answer

def tier_1_clip(entries: list[Entry], start):
    """
    Prior to 'start' shorten all entries other than system, user, and briefing (system is at 0)
    """
    old = []                                         
    for i in range(1, start):
        e = entries[i]
        if e.keep_me():
            item = e.msg
        else:
            item = {
                "role": e.msg["role"],
                "content": shorten(e.msg["content"], 60),
            }

        old.append(Entry(e.kind, item))

    candidate = [entries[0]] + old 
    return candidate


def tier_2_summarize(aux_lm, work, prior_entries: list[Entry] ):
    """
    Take all entries up to 'start' except current and 0th (which is the system prompt), skipping 'user' and 'briefing
    """
    gone = [e for i, e in enumerate(prior_entries) if (0 < i) and (not e.keep_me)]
    if gone:
        excerpt = render(gone)
        content = f"EXISTING NOTES:\n{work or '(none)'}\n\nNEW EXCERPT:\n{excerpt}"
        msgs = [
                {"role": "system", "content": NOTES_PROMPT},
                {"role": "user", "content": content}
                ]
        answer = PACER.call_model(aux_lm, msgs).strip()
    else:
        answer = ''
    return answer

def tier_3_force_fit(entries: list[Entry], budget, report_del_warn=lambda level, message: None):
    """Last resort, no model: halve the largest message that is not pinned until the call fits."""
    entries = list(entries)
    # pinned are 1st, last and any user msg
    pinned = lambda i: (i == 0) or (i == len(entries) - 1) or (entries[i].keep_me())
    by_size = lambda i: count_tokens(entries[i].msg["content"])

    while size(entries) > budget:
        candidates = [i for i in range(len(entries)) if not pinned(i)]
        # if all messages are pinned then we don't have any candidates to shorten
        if not candidates:
            break

        # longest among candidates
        idx = max(candidates, key=by_size)
        kind, m = entries[idx]
        n = count_tokens(m["content"])
        # if longest message is so short, benefit of shortening it is too small 
        if n <= 30:
            oldest = min(candidates) # drop the oldest, the notes cover older work            
            oldest_msg = entries[oldest].msg
            warning = f'Compaction deleted short message {oldest_msg["role"]}:{oldest_msg["content"]}'
            report_del_warn('warning', warning) 
            del entries[oldest]
        else:
            entries[idx] = Entry(kind, {"role": m["role"], "content": shorten(m["content"], n // 2)})
    return entries


def compact(aux_lm, entries: list[Entry], budget, memory, report_error=lambda level, message: None, low=0.6, window_frac=0.35):
    """
    entries: [(kind, message)]
    memory: {"users": [every real user message, oldest first, the current one last], "work": notes}."""
    
    cur_usr_msg = max(i for i, e in enumerate(entries) if e.kind == EntryKind.USER)       # the message being worked on
    start = recent_start(entries, window_frac * budget)
    window = entries[start:]

    # tier 1, try clipping, no model
    candidate = tier_1_clip(entries, start) + window
    if size(candidate) <= low * budget:
        return candidate
    
    # tier 2, aux model
    try:                                              
        # update the work summary only if summarizitaion produced non-empty summary
        new_summary = tier_2_summarize(aux_lm, memory["work"], entries[:start])
        if new_summary:
            memory["work"] = new_summary 
    except BudgetExceeded:
        raise
    except Exception as ex:
        error = f"notes not updated, {type(ex).__name__}: {str(ex)[:200]}"
        report_error('error', error)                                          
    
    # keep the old notes; tier 3 still could makes it fit
    briefing_entry = Entry(EntryKind.BRIEFING, {"role": "user", "content": make_briefing(memory["users"][:-1], memory["work"], budget)})
    pinned_current = [entries[cur_usr_msg]] if cur_usr_msg < start else []
    summarized = [entries[0], briefing_entry] + pinned_current + window

    if size(summarized) < size(candidate):
        candidate = summarized
    ff = tier_3_force_fit(candidate, budget, report_error) 
    return ff    

