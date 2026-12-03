import threading, time, random

from openai import RateLimitError

from cs329z_hw1.llm import LM
from cs329z_hw1.types import LMCallable

class Pacer:
    def __init__(self, per_minute):
        self.gap = 60.0 / per_minute
        self.lock = threading.Lock()
        self.next = 0.0
    def wait(self):
        with self.lock:                       # reserve a slot under the lock...
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.gap
        time.sleep(max(0.0, start - now))     # ...sleep outside it
    
    def call_model(self, lm: LMCallable, messages: list[dict], max_retries: int = 3) -> str:
        for attempt in range(max_retries + 1):
            if isinstance(lm, LM):
                self.wait()
            try:
                return lm(messages) or ""
            except RateLimitError as e:
                if attempt == max_retries:
                    raise
                print(f"Rate limited (attempt {attempt + 1}), sleeping: {str(e)[:120]}")
                time.sleep(20 + random.random() * 10)
        return "unreachable line of code"

PACER = Pacer(per_minute=18) 