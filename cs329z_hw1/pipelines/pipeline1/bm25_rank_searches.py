from cs329z_hw1 import data
from cs329z_hw1.pipelines.pipeline1.bm25 import bm25_build_index, bm25_search
from tests.helpers import load_fixture   # your module name

emails = data.load_emails()
id_to_pos = {e["id"]: i for i, e in enumerate(emails)}
index = bm25_build_index([data.email_text(e) for e in emails])    # build docs the way the test does

# queries = [(query_text, [relevant email ids]), ...]  <- load from the test's fixture
queries = load_fixture("bm25_queries.json")
rows = []
for query_dict in queries:
    query = query_dict['query']
    relevant = query_dict['relevant']
    ranked = [d for d, _ in bm25_search(index, query, 1000)]
    pos = {d: r + 1 for r, d in enumerate(ranked)}                 # 1-based rank
    ranks = [pos.get(id_to_pos[i]) for i in relevant]              # None = not retrieved at all
    recall10 = sum(r is not None and r <= 10 for r in ranks) / len(relevant)
    rows.append((recall10, query, ranks))

for recall10, query, ranks in sorted(rows)[:6]:                    # worst first
    print(f"{recall10:.2f}  {query!r}  ranks={ranks}")