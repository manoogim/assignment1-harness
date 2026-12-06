from collections import defaultdict
import heapq
import math
from collections import Counter

from cs329z_hw1 import tokenizer

class BM25Doc:
    def __init__(self, doc_id, text):
        tokens = tokenizer.tokenize(text)
        # mapping {token : frequency}
        self.term_freqs = Counter(tokens)
        self.id = doc_id
        self.len = len(tokens)

    def __repr__(self) -> str:
        me = f'*(*id:{self.id}, doc len:{self.len}, distinct tokens: {len(self.term_freqs)}*)*'
        return me

    def set_doc_norm(self, k1, b, avg_dl):
        self.doc_norm = k1 * (1 - b + b * self.len / avg_dl)

    def tf_component(self, token, k1):
        term_freq = self.term_freqs.get(token)
        assert term_freq is not None, f'Token lookup: {token} in {self}'
        assert self.doc_norm is not None, 'Doc norm should be precomputed'
        denom = term_freq + self.doc_norm
        numerator = term_freq * (k1 + 1)
        score = numerator / denom
        return score
        

class BM25Index:
    def __init__(self, docs: list[str], k1 = 1.5, b = 0.75):
        # mappings token -> list of docs
        self.postings = defaultdict(list[BM25Doc])
        
        doc_len_arr = []
        for doc_id, text in enumerate(docs):
            doc = BM25Doc(doc_id, text)
            doc_len_arr.append(doc.len)
            for term, _ in doc.term_freqs.items():
                cur_freq_list = self.postings[term]
                cur_freq_list.append(doc)
        
        n_docs = len(docs)
        total_len = sum(doc_len_arr)
        avg_dl = float(total_len) / n_docs if n_docs > 0 else 1.0
  
        for lst in self.postings.values():
            for doc in lst:
                doc.set_doc_norm(k1, b, avg_dl)

        self.n_tokens = total_len
        self.n_docs = n_docs  
        self.k1 = k1

    def __repr__(self):
        me = f'N={self.n_docs} | total tokens ={self.n_tokens} | num postings ={len(self.postings)}'
        return me
    
    

    def token_score(self, token):
        """
        returns mappings {doc_id : token score}
        """
        found_docs = self.postings.get(token, []) # empty list is plausible for some tokens
        
        # how rare is token whose frequency is doc_freq
        doc_freq = len(found_docs)
        idf = math.log(1 + (self.n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

        doc_scores = defaultdict(float)
        for doc in found_docs:
            term_score = doc.tf_component(token, self.k1)
            my_score = idf * term_score
            doc_scores[doc.id] = my_score
        return doc_scores

    def term_scores(self, tokens, top_k):
        all_scores = defaultdict(float)
        for token in tokens:
            scores = self.token_score(token)
            for doc_id, s in scores.items():
                all_scores[doc_id] += s

        # desc by score, then asc by doc id
        ranked_scores = heapq.nlargest(top_k, all_scores.items(), key=lambda kv: (kv[1], -kv[0]))
        return ranked_scores

    def search(self, query: str, top_k: int):
        tokens = sorted(set(tokenizer.tokenize(query)))
        result = self.term_scores(tokens, top_k)
        return result

def bm25_build_index(docs: list[str]) -> BM25Index:
    """Problem (bm25).

    Build and return a BM25 index over ``docs``. Document ids are list
    positions. Tokenize with ``cs329z_hw1.tokenizer.tokenize``. A document
    with no tokens is still a document (it counts in N and in the average
    length). The returned object is opaque to the tests; they only pass it
    back to ``run_bm25_search``. The index over the archive must build in
    under 15 seconds.
    """
    index = BM25Index(docs)
    return index



def bm25_search(index: BM25Index, query: str, k: int) -> list[tuple[int, float]]:
    """Problem (bm25).

    Return the top-k ``(doc_id, score)`` pairs for ``query`` as
    ``(int, float)`` tuples, best first, ties broken by lower doc_id (the
    document's position in the ``docs`` list given to ``run_bm25_build``).

    Rules the tests check:
    * Scores follow the handout's formula (k1 = 1.5, b = 0.75, Lucene IDF)
      to within 1e-6. The query is tokenized like the documents, and a term
      repeated in the query counts once.
    * A document that shares no term with the query is never returned, so
      the list may be shorter than k. A query with no tokens, or whose terms
      occur in no document, returns [].
    * A search reads only the index entries of the query's terms: 20 ms per
      query on average over the archive, and 2 ms for a term that occurs in
      3 of 200,000 documents.
    """
    result = index.search(query, k)
    return result