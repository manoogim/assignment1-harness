import math
from collections import Counter
from cs329z_hw1 import data
from cs329z_hw1.tokenizer import tokenize

emails = data.load_emails()
toks = [tokenize(data.email_text(e)) for e in emails]       # same text the index was built from
df = Counter()
for t in toks:
    df.update(set(t))
N, avg = len(toks), sum(map(len, toks)) / len(toks)

def explain(email_id, query, k1=1.5, b=0.75):
    pos = next(i for i, e in enumerate(emails) if e["id"] == email_id)
    tf, dl, total = Counter(toks[pos]), len(toks[pos]), 0.0
    print(f"{email_id}: {dl} tokens (avg {avg:.0f})")
    for term in sorted(set(tokenize(query))):
        n = df[term]
        idf = math.log(1 + (N - n + 0.5) / (n + 0.5)) if n else 0.0
        f = tf[term]
        c = idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avg)) if f else 0.0
        total += c
        print(f"  {term:10s} df={n:6d} idf={idf:5.2f} tf={f:3d} contribution={c:6.2f}")
    print(f"  total = {total:.3f}")

explain("em-15225", "who leads the basin analytics move")   # the weak result
explain("em-21318", "who leads the basin analytics move")   # a true match, for comparison