import math, random
from cs329z_hw1.pipelines.pipeline1.bm25 import BM25Index
from cs329z_hw1.tokenizer import tokenize

def brute(docs, query, k, k1=1.5, b=0.75):
    toks = [tokenize(d) for d in docs]
    N, avg = len(docs), sum(map(len, toks)) / len(docs)
    out = []
    for i, t in enumerate(toks):
        s = 0.0
        for term in set(tokenize(query)):
            n = sum(term in x for x in toks)
            f = t.count(term)
            if f:
                s += math.log(1 + (N - n + .5) / (n + .5)) * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avg))
        if s > 0:
            out.append((i, s))
    return sorted(out, key=lambda x: (-x[1], x[0]))[:k]

def test_matches_brute_force():
    rng = random.Random(0)
    vocab = [f"w{i}" for i in range(30)]
    docs = [" ".join(rng.choices(vocab, k=rng.randint(0, 25))) for _ in range(200)]  # includes empty docs
    idx = BM25Index(docs)
    for _ in range(50):
        q = " ".join(rng.choices(vocab + ["missing"], k=rng.randint(0, 5)))
        got, want = idx.search(q, 10), brute(docs, q, 10)
        assert [d for d, _ in got] == [d for d, _ in want]
        assert all(abs(a[1] - b_[1]) < 1e-9 for a, b_ in zip(got, want))