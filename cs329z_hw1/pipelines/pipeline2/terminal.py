from pathlib import Path

from cs329z_hw1 import sandbox
from cs329z_hw1.tokens import CHARS_PER_TOKEN, count_tokens

def clip(text: str, max_tokens: int) -> tuple[str, int, int]:
    """
    Keep the start and the end of text so it fits max_tokens, in whole lines. -> (text shown, number of lines left out)
    Any terminal's command's output will be made small enough that the model's context stays within budget.
    It shows only the start and end of long output in whole lines, with a count of what was left out, 
    so the model can then look up the rest in the saved full-output file with grep or sed.
    """
    max_tokens = max(1, max_tokens)
    if count_tokens(text) <= max_tokens:
        return text, 0, 0

    lines = non_splitlines(text)
    budget = max_tokens * CHARS_PER_TOKEN             # characters; will be shrunk until the result fits
    while True:
        head, tail = figure_head_tail(lines, budget)

        if head + tail == 0:                         # one enormous line: cut inside it
            omitted_count = 0
            almost_half = budget // 2
            shown = text[: almost_half] + "[... characters omitted ...]" + text[-almost_half:]

        else:
            omitted_count = len(lines) - head - tail
            mid_part = f"[... {omitted_count} lines omitted ...]\n"
            shown = "".join(lines[:head]) + mid_part + "".join(lines[len(lines) - tail:])

        if count_tokens(shown) <= max_tokens:
            return shown, head, tail

        if budget > 100:
            # keep shrinking 
            budget = int(budget * 0.8)
        else:
            return shown, head, tail

def non_splitlines(text: str) -> list[str]:
    """Lines as wc -l and sed number them: split on \\n only (str.splitlines also splits on \\x0c, \\u2028, ...)."""
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
    
def figure_head_tail(lines, budget):
    head = tail = size = 0
    while head + tail < len(lines):              # take lines from both ends, alternately
        from_head = head <= tail
        line = lines[head] if from_head else lines[len(lines) - 1 - tail]
        if size + len(line) > budget:
            break
        size += len(line)
        head, tail = (head + 1, tail) if from_head else (head, tail + 1)
    return head, tail


def describe_out(stdout:str, stdout_tokens, workspace, file_numbers) -> tuple[str, bool]:
    clipped_out, head, tail = clip(stdout, stdout_tokens)
    if clipped_out == stdout:
        return f'stdout:\n{clipped_out}', True
    
    note, ok_flag = handle_large_content(stdout, head, tail, 'stdout', workspace, file_numbers)
    return f'stdout:\n{note}\n{clipped_out}', ok_flag

def describe_err(stderr:str, stderr_tokens, workspace, file_numbers):
    clipped_err, head, tail = clip(stderr, stderr_tokens)
    note = f'std_err:\n{clipped_err}'
    if  clipped_err != stderr:
        more_note, _ = handle_large_content(stderr, head, tail, 'stderr',  workspace, file_numbers)
        note = f'{note}\n{more_note}'
    return note

def handle_large_content (large_content: str, head, tail, kind: str, workspace, file_numbers) -> tuple[str, bool]:
    try:
        total = len(non_splitlines(large_content))
        name = f"{kind}_{next(file_numbers)}.txt"
        ws = sandbox.make_workspace(workspace) if workspace is not None else sandbox.default_workspace()
        f = Path(ws) / name
        f.write_text(large_content, encoding="utf-8")
        note = (f"\n[Result has total {total:,} lines ({len(large_content):,} characters). Only the first {head} and last {tail} lines are shown. The full output is saved as {name} in the working directory. "
                    f"Search it with grep, or read part of it with sed -n 'START,ENDp' {name}.]")
        ok_flag = True

    except Exception as e:
        note = elaborate_error(e)
        ok_flag = False
    
    return f"\n{note}", ok_flag

def elaborate_error(e: Exception) -> str:
    error_code = getattr(e, "errno", None)
    strerror = getattr(e, "strerror", None)

    if error_code is not None and strerror is not None:
        return (
            f"{type(e).__name__}: "
            f"error_code={error_code}, "
            f"strerror={strerror or str(e)}"
        )
    else:
        return f"{type(e).__name__}: {e}" 
