from enum import StrEnum
from typing import NamedTuple

from cs329z_hw1.llm import BudgetExceeded
from cs329z_hw1.pipelines.pipeline2.compact_aux import Memory, shorten, tier_2_summarize
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import Message

TRIGGER_FRACTION = 0.95          # compaction runs when the context is larger than this
TIER1_TARGET_FRACTION = 0.75     # tier 1 (clipping, no model) is accepted if it reaches this size or less
WINDOW_FRACTION = 0.35           # the recent messages kept word for word may take up to this much

# Sizes in tokens
OLD_ENTRY_TOKENS = 60            # tier 1: an old result or reply is clipped to this size
TINY_MESSAGE_TOKENS = 30         # tier 3: at or below this, halving does not help, so the message is deleted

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

def is_compact_needed(entries: list[Entry], budget: int, high = TRIGGER_FRACTION):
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
                "content": shorten(e.msg["content"], OLD_ENTRY_TOKENS),
            }

        old.append(Entry(e.kind, item))

    candidate = [entries[0]] + old 
    return candidate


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
        if n <= TINY_MESSAGE_TOKENS: 
            oldest = min(candidates) # drop the oldest, the notes cover older work            
            oldest_msg = entries[oldest].msg
            warning = f'Compaction deleted short message {oldest_msg["role"]}:{oldest_msg["content"]}'
            report_del_warn('warning', warning) 
            del entries[oldest]
        else:
            entries[idx] = Entry(kind, {"role": m["role"], "content": shorten(m["content"], n // 2)})
    return entries


def compact(aux_lm, entries: list[Entry], budget, memory: Memory, report_error=lambda level, message: None):
    """
    entries: [(kind, message)]
    memory: {"users": [every real user message, oldest first, the current one last], "work": notes}."""
    
    cur_usr_msg = max(i for i, e in enumerate(entries) if e.kind == EntryKind.USER)       # the message being worked on
    start = recent_start(entries, WINDOW_FRACTION * budget)
    window = entries[start:]

    # tier 1, try clipping, no model
    candidate = tier_1_clip(entries, start) + window
    if size(candidate) <= TIER1_TARGET_FRACTION * budget:
        return candidate
    
    # tier 2, aux model
    try:                                              
        # update the work summary only if summarizitaion produced non-empty summary
        new_summary, brief = tier_2_summarize(aux_lm, memory, entries[:start], budget)
        if new_summary:
            memory["work"] = new_summary
            pinned_current = [entries[cur_usr_msg]] if cur_usr_msg < start else []
            briefing_entry = Entry(EntryKind.BRIEFING, {"role": "user", "content": brief})
            summarized = [entries[0], briefing_entry] + pinned_current + window 
        else:
            summarized = candidate
    except BudgetExceeded:
        raise
    except Exception as ex:
        error = f"notes not updated, {type(ex).__name__}: {str(ex)[:200]}"
        report_error('error', error)
        summarized = candidate                                          
    
    # keep the old notes; tier 3 still could makes it fit
    if size(summarized) < size(candidate):
        candidate = summarized
    if size(candidate) <= budget:
        return candidate
    
    final_canididate = tier_3_force_fit(candidate, budget, report_error) 
    return final_canididate    

