from enum import StrEnum
from typing import NamedTuple

from cs329z_hw1.llm import BudgetExceeded
from cs329z_hw1.pipelines.pacer import PACER
from cs329z_hw1.pipelines.pipeline2.terminal import clip
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import Message

NOTES_PROMPT = """\
You are compacting a conversation between a user and an AI assistant so the \
assistant can continue working with less context. You are writing a briefing \
for the assistant itself, not a summary for a human reader.

Return a briefing with exactly these four sections, in this order:

REQUEST: The user's original request in one sentence. Keep the original wording for proper nouns, numbers, and dates.

CONSTRAINTS: Every constraint the user has stated — date ranges, exclusions, \
format requirements, scope, persona facts, version requirements, or anything \
else that limits what a valid answer can be. Quote the user's words where the \
exact phrasing matters. Write "none" if the user stated no constraints.

WORK DONE: A short list of every tool the assistant called, in order. For each: \
the tool name, the key arguments (query string, doc_id, email_id, command), and \
what came back — the count, the top hit, the fact found. Use your own words for \
what came back.

STATE: What the assistant knows now and what it still needs. If it has found the \
answer, state the answer. If it is partway through, state what is missing.

NAMES: A plain list of every email id, doc id, person name, date, project name, \
and other identifier the assistant has seen and may need to reuse.

Aim for 100-200 words total.
"""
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

def tier_1_clip(entries: list[Entry], cur_usr_msg, start):
    """
    Prior to 'start' shorten all entries other than system, user, and briefing (system is at 0)
    """
    old = []                                         
    for i in range(1, start):
        e = entries[i]
        keep = (i == cur_usr_msg )or (e.kind in ("user", "briefing"))
        if keep:
            item = e.msg
        else:
            item = {
                "role": e.msg["role"],
                "content": shorten(e.msg["content"], 60),
            }

        old.append(Entry(e.kind, item))

    candidate = [entries[0]] + old 
    return candidate


def tier_2_summarize(aux_lm, work, entries: list[Entry], cur_usr_msg, start ):
    """
    Take all entries up to 'start' except current and 0th (which is the system prompt), skipping 'user' and 'briefing
    """
    gone = [e for i, e in enumerate(entries[:start]) if (0 < i) and (i != cur_usr_msg) and (e.kind not in ("user", "briefing"))]
    excerpt = render(gone)
    content = f"EXISTING NOTES:\n{work or '(none)'}\n\nNEW EXCERPT:\n{excerpt}"
    msgs = [
            {"role": "system", "content": NOTES_PROMPT},
            {"role": "user", "content": content}
            ]
    answer = PACER.call_model(aux_lm, msgs).strip()
    return answer

def tier_3_force_fit(entries: list[Entry], budget, report_del_warn=lambda message: None):
    """Last resort, no model: halve the largest message that is not pinned until the call fits."""
    entries = list(entries)
    # pinned are 1st, last and any user msg
    pinned = lambda i: (i == 0) or (i == len(entries) - 1) or (entries[i].kind == EntryKind.USER)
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
            report_del_warn(f'Compaction deleted short message **{oldest_msg["role"]}:{oldest_msg["content"]}**') 
            del entries[oldest]
        else:
            entries[idx] = Entry(kind, {"role": m["role"], "content": shorten(m["content"], n // 2)})
    return entries


def compact(aux_lm, entries: list[Entry], budget, memory, report_error=lambda message: None, low=0.6, window_frac=0.35):
    """
    entries: [(kind, message)]
    memory: {"users": [every real user message, oldest first, the current one last], "work": notes}."""
    
    cur_usr_msg = max(i for i, e in enumerate(entries) if e.kind == EntryKind.USER)       # the message being worked on
    start = recent_start(entries, window_frac * budget)
    window = entries[start:]

    # tier 1, try clipping, no model
    candidate = tier_1_clip(entries, cur_usr_msg, start) + window
    if size(candidate) <= low * budget:
        return candidate
    
    # tier 2, aux model
    try:                                              
        # update the work summary only if summarize() produced non-empty summary
        new_summary = tier_2_summarize(aux_lm, memory["work"],entries, cur_usr_msg, start)
        if new_summary:
            memory["work"] = new_summary 
    except BudgetExceeded:
        raise
    except Exception as ex:
        report_error(f"notes not updated, {type(ex).__name__}: {str(ex)[:200]}")                                          
    
    # keep the old notes; tier 3 still could makes it fit
    briefing_entry = Entry(EntryKind.BRIEFING, {"role": "user", "content": make_briefing(memory["users"][:-1], memory["work"], budget)})
    pinned_current = [entries[cur_usr_msg]] if cur_usr_msg < start else []
    ff_entries = [entries[0], briefing_entry] + pinned_current + window
    ff = tier_3_force_fit(ff_entries, budget, report_error) 
    return ff    

