import threading

from cs329z_hw1 import data
from cs329z_hw1.pipelines.pipeline1.bm25 import BM25Index, bm25_search
from cs329z_hw1.types import Email

class EmailSearchIndex:

    def __init__(self):
        self._lock = threading.Lock()
        self._archive: list[Email] | None = None
        self._index: BM25Index | None = None

    def _ready(self) -> tuple[list[Email], BM25Index]:
        if self._index is None:
            with self._lock:
                if self._index is None:
                    archive = data.load_emails()
                    self._archive = archive
                    self._index = BM25Index([data.email_text(e) for e in archive])   # assigned last
        return self._archive, self._index                                            # type: ignore[return-value]

    def get(self, email_id: str) -> Email | None:
        emails = (e for e in data.load_emails() if e["id"] == email_id)
        return next(emails, None)

    def search(self, query: str, k: int = 5) -> list[Email]:
        archive, index = self._ready()
        search_results = bm25_search(index, query, k)
        return [archive[i] for i, _ in search_results]

    def reset(self) -> None:                            # for tests that patch the loader
        with self._lock:
            self._archive = self._index = None


EMAIL_INDEX = EmailSearchIndex()