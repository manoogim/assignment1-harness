import threading

from cs329z_hw1 import data
from cs329z_hw1.pipelines.pipeline1.bm25 import BM25Index, bm25_search
from cs329z_hw1.types import Email

class EmailSearchIndex:

    def __init__(self):
        self._lock = threading.Lock()
        self._archive: list[Email] | None = None
        self._by_id: dict[str, Email] | None = None
        self._index: BM25Index | None = None

    @property
    def archive(self) -> list[Email]:
        if self._archive is None:
            with self._lock:
                if self._archive is None:
                    emails = data.load_emails()
                    self._by_id = {e["id"]: e for e in emails}
                    self._archive = emails              # assigned last: readers see a complete state
        return self._archive

    @property
    def index(self) -> BM25Index:
        archive = self.archive                          # make sure archive exists outside the lock, so prevents deadlock 
        if self._index is None:
            with self._lock:
                if self._index is None:
                    self._index = BM25Index([data.email_text(e) for e in archive])
        return self._index

    def get(self, email_id: str) -> Email | None:
        self.archive                                    # makes sure _by_id exists
        return self._by_id.get(email_id) if self._by_id else None

    def search(self, query: str, k: int = 5) -> list[Email]:
        archive = self.archive
        search_results = bm25_search(self.index, query, k)
        return [archive[i] for i, _ in search_results]

    def reset(self) -> None:                            # for tests that patch the loader
        with self._lock:
            self._archive = self._by_id = self._index = None


EMAIL_INDEX = EmailSearchIndex()