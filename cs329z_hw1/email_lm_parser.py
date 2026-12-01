"""
Examples of model replies and expected extraction results.

+-------------------------------------------------------------+------------------------------------------+
| Reply Result                                                | Output                          |
+-------------------------------------------------------------+------------------------------------------+
| SEARCH: budget review room                                  | search "budget review room"              |
| I need more information. Next query: budget review room     | search "budget review room"              |
| {"action": "search", "query": "budget review room"}         | search "budget review room"              |
| <search>budget review room</search>                         | search "budget review room"              |
| ''                                                          | none                                     |
| The answer is room 101, based on em-99999 and em-00000.     | answer "room 101", ids em-99999, em-00000 |
| ANSWER SEARCH QUERY FINAL SUPPORT em-99999                  | none (every marker's value is another    |
| answer: search: query: final:                               | label)                                   |

| %%% <<>> lorem ipsum {]                                     | none                                     |
+-------------------------------------------------------------+------------------------------------------+
"""

import json
import re


_EM_ID = re.compile(r"\bem-\d+\b", re.I)
_KEY = r"(?:search|query|next query|new query|answer|final answer|final|support)"
_SEARCH_TAG = re.compile(r"<search>(.*?)</search>", re.I | re.S)
_SEARCH_LINE = re.compile(r"(?:next query|new query|search|query)\s*:\s*([^\n]+)", re.I)
_ANSWER = re.compile(r"(?:final answer|answer)\s*(?::|\bis\b)\s*([^\n]+)", re.I)


def _value(s):
    """A usable value, or None (empty, or just another label like 'query: final:')."""
    s = s.strip().strip("\"'`").strip()
    return None if not s or re.match(rf"{_KEY}\s*:", s, re.I) else s


def _from_json(t):
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(t[i:j + 1])
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    d = {str(k).lower(): v for k, v in d.items()}
    status = str(d.get("status") or d.get("action") or "").lower()
    if status in ("search", "retry"):
        q = d.get("query") or d.get("new_question")
        q = _value(q) if isinstance(q, str) else None
        return ("search", q) if q else ("none",)
    if status in ("give_up", "quit"):
        return ("none",)
    a = d.get("answer")
    a = _value(a) if isinstance(a, str) else None
    if a:
        ids = d.get("support")
        ids = [x for x in ids if isinstance(x, str)] if isinstance(ids, list) else _EM_ID.findall(t)
        return ("done", a, ids)
    return None


def parse_reply_robustly(text):
    """-> ("search", query) | ("done", answer, ids) | ("none",). Never raises."""
    # t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", (text or "").strip())
    # if not t:
    #     return ("none",)
    r = _from_json(text)
    if r:
        return r
    # m = _SEARCH_TAG.search(t)
    # if m and _value(m.group(1)):
    #     return ("search", _value(m.group(1)))
    # for m in _SEARCH_LINE.finditer(t):
    #     if _value(m.group(1)):
    #         return ("search", _value(m.group(1)))
    # m = _ANSWER.search(t)
    # if m:
    #     a = re.split(r"[,;]?\s*(?:based on|supported by|see)\b", m.group(1))[0]
    #     if _value(a):
    #         return ("done", _value(a), _EM_ID.findall(t))
    return ("none",)
