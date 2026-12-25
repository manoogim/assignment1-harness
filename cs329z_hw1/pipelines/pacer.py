import threading, time, random

from openai import RateLimitError, APIConnectionError, APITimeoutError, InternalServerError, BadRequestError
from cs329z_hw1.llm import LM
from cs329z_hw1.types import LMCallable

class ModelCallFailed(Exception):
    pass

TRANSIENT = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)

from cs329z_hw1 import llm as _llm

def _is_cached(lm, messages) -> bool:
    try:
        key = lm._key(messages)
        return bool(lm.cache) and (_llm._cache_dir() / key[:2] / f"{key}.json").exists()
    except Exception:          # anything unexpected: treat as a miss, so the pacer simply waits
        return False
    
class Pacer:
    def __init__(self, per_minute):
        self.gap = 60.0 / per_minute
        self.lock = threading.Lock()
        self.next = 0.0
        self.waited = 0.0; self.calls = 0; self.rl_sleep = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.gap
            self.waited += (start - now)          # already >= 0 here
            self.calls += 1
        time.sleep(max(0.0, start - now)) # ...sleep outside lock

    def show_stats(self):
        stats = f'waited: {self.waited:.1f} sec | calls: {self.calls} | slept: {self.rl_sleep:.1f} sec'
        print(stats)

    def call_model(self, lm: LMCallable, messages: list[dict], max_retries: int = 3) -> str:
        for attempt in range(max_retries + 1):
            if isinstance(lm, LM) and not _is_cached(LM, messages):
                self.wait()
            try:
                return lm(messages) or ""
            
            except TRANSIENT as e:
                if attempt == max_retries:
                    raise ModelCallFailed(f"{type(e).__name__}: {str(e)[:200]}") from e
                sleep_time = 20 + random.random() * 10
                with self.lock:
                    self.rl_sleep += sleep_time
                time.sleep(sleep_time)
            
            except BadRequestError as e:                                           # e.g. "prompt flagged"
                if attempt >= 1:
                    raise ModelCallFailed(f"request rejected by provider: {str(e)[:200]}") from e
                time.sleep(1.0)
        
        raise AssertionError( "unreachable line of code" )

PACER = Pacer(per_minute=18) 