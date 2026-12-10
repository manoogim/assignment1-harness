import re
import threading
from typing import NamedTuple

from cs329z_hw1 import data
from cs329z_hw1.pipelines.pipeline1.bm25 import BM25Index, bm25_search
from cs329z_hw1.tokenizer import tokenize
from cs329z_hw1.tokens import count_tokens
from cs329z_hw1.types import DocWindow

_EFFECTIVE = re.compile(r"^(Effective|Date):\s*(\d{4}-\d{2}-\d{2})", re.M)

def doc_entry( doc: dict) -> dict:
    doc_id: str = doc['doc_id']
    text: str = doc['text']
    # effective date
    m = _EFFECTIVE.search(text)
    if m:
        dt = m.group(2)
    else:
        m = re.search(r"(\d{4}-\d{2})", doc_id)          # announcements and memos carry a month in the name
        dt = f"{m.group(1)} (posted)" if m else None
    
    result = {
        'doc_id': doc_id,
        'title': doc['title'],
        'lines': doc['text'].splitlines(),
        'effective_date': dt
    }
    return result

class Position(NamedTuple):
    doc_id:str
    line_number: int
    line: str

class DocIndex:
    """Everything search and read need. Built from docs."""
    def __init__(self, docs: list[dict]):
        self.docs = {d["doc_id"]: doc_entry(d) for d in docs} 
        self.where: list[Position] = []     # position = (doc_id, line number, line)
        texts = []
        for doc_id, doc in self.docs.items():
            heading = ""
            for n, line in enumerate(doc["lines"], start=1):
                if line.startswith("#"):
                    heading = line.lstrip("# ").strip()  # remember the section, don't index the heading as evidence
                elif line.strip():
                    pos = Position(doc_id, n, line)
                    self.where.append(pos)
                    # texts.append(f'{line}')
                    texts.append(f'{heading} {line}')   # context words help the line match
        self.bm25 = BM25Index(texts)

    def search_docs(self, query: str, k: int = 5) -> list[dict]:
        out = []
        search_results = bm25_search(self.bm25, query, k)
        for pos, _ in search_results[:k]:
            doc_id, n, line = self.where[pos]
            the_doc = self.docs[doc_id]
            
            s = snippet_for(the_doc['lines'], n)
            dd = {"doc_id": doc_id, "title": the_doc["title"], "snippet": s, "line": n, "effective_date": the_doc["effective_date"] }
            out.append(dd) 

        return out

    def read_doc(self, doc_id: str, start_line: int = 1, max_tokens: int = 800) -> DocWindow: 
        """
        Read a doc window from start_line, until max_tokens is reached. 
        In return dict include the window text, end_line and total_lines , 
        which can be used to tailor reading next window as read_doc(doc_id, end_line+1)
        """
        if self.docs.get(doc_id) is None:
            raise ValueError(f'Unknown doc_id:{doc_id}')
        
        lines = self.docs[doc_id]['lines']
        n = len(lines)
        if not 1 <= start_line <= n:
            raise ValueError(f"start_line must be between 1 and {n} (inclusive)")
               
        def text_btwn(pos_lo: int, pos_hi: int) -> str:
            txt = "\n".join(lines[pos_lo:pos_hi])
            return txt

        # According to visual inspection of Cardinal docs, max token count across all docs is 129
        # Although we allow max_tokens = 800 as default, it is important to have this check in case callers pass a smaler max_tokens
        text = text_btwn(start_line-1, start_line)
        this_tokens = count_tokens(text)
        if this_tokens > max_tokens:
            raise ValueError(f'Window of {max_tokens} tokens is too tight for this text ({this_tokens} tokens) ')
        
        end = start_line                                        # at least this line, even if long       
        while end < n:
            text = text_btwn(start_line-1,end + 1)
            if count_tokens(text) > max_tokens:
                break
            else:
                end += 1
        # since index is 1-based, result begins from start_line - 1
        text = text_btwn(start_line -1, end)
        return {"doc_id": doc_id, "start_line": start_line, "end_line": end, "total_lines": n, "text": text}


    
# snippet must share 4 consecutive tokens with its document (SNIPPET_SHARED_RUN = 4, compared by tokenize) and must stay within 150 tokens (count_tokens).
def snippet_for(lines: list[str], n: int, min_tokens: int = 12, max_tokens: int = 140) -> str:
    num_lines = len(lines)
    # lo, hi = table_bounds()
    lo = hi = n - 1     # 0-based window of lines around the match
    def text() -> str:
        return "\n".join(l.strip() for l in lines[lo:hi + 1] if l.strip())
    
    while True:
        txt = text()
        if len(tokenize(txt)) >= min_tokens:
            break

        if hi + 1 < num_lines:
            hi += 1; moved = "hi"
        elif lo > 0:
            lo -= 1; moved = "lo"                     # at the end of the document, grow backwards
        else:
            break

        txt = text()
        if count_tokens(txt) > max_tokens:         # undo and stop
            hi, lo = (hi - 1, lo) if moved == "hi" else (hi, lo + 1)
            break
    return text()

def table_bounds(lines: list[str], i: int) -> tuple[int, int]:      # i is 0-based
    lo = hi = i
    while lo > 0 and lines[lo - 1].lstrip().startswith("|"): lo -= 1
    while hi + 1 < len(lines) and lines[hi + 1].lstrip().startswith("|"): hi += 1
    return lo, hi

class DocStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._index: DocIndex | None = None

    def get(self) -> DocIndex:
        if self._index is None:
            with self._lock:
                if self._index is None:
                    self._index = DocIndex(data.load_docs())   # built into one object, then one assignment
        return self._index

    def reset(self) -> None:                                   # for tests that patch the loader
        with self._lock:
            self._index = None

DOCS = DocStore()