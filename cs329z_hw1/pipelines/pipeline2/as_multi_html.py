import html
import json
import re
from datetime import datetime
from pathlib import Path

COLORS = {
    "system": ("#1c1917", "#a8a29e", "SYSTEM"),
    "user": ("#1e293b", "#38bdf8", "USER"),
    "assistant": ("#18181b", "#a78bfa", "ASSISTANT"),
    "error": ("#2a1215", "#f87171", "SYSTEM FEEDBACK / ERROR"),
    "tool_call": ("#172554", "#60a5fa", "TOOL CALL"),
    "tool_result": ("#052e16", "#4ade80", "TOOL RESULT"),
    "compaction": ("#422006", "#fbbf24", "COMPACTION"),
}

# Tracks {output_path: {item_index: datetime}} across live updates
_TIME_CACHE: dict[str, dict[int, datetime]] = {}

def _approx_tokens(obj: dict) -> int:
    return max(1, len(json.dumps(obj)) // 4)

def _normalize(item: dict) -> dict:
    if "type" in item:
        return item

    role = item.get("role", "unknown")
    content = str(item.get("content", ""))

    if role == "user":
        if content.startswith("[System Feedback]"):
            return {"type": "error", "content": content.replace("[System Feedback]", "", 1).strip()}
        m = re.match(r'^<tool_result\s+name="([^"]+)">\s*(.*?)\s*</tool_result>$', content, re.DOTALL)
        if m:
            return {"type": "tool_result", "name": m.group(1), "content": m.group(2)}

    if role == "assistant":
        m = re.match(r'^<tool_call>\s*(\{.*\})\s*</tool_call>$', content, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(1))
                return {"type": "tool_call", "name": parsed.get("name", ""), "args": parsed.get("args", {})}
            except json.JSONDecodeError:
                pass

    return {"type": role, "content": content}

def _render_body(norm: dict) -> str:
    t = norm.get("type", "unknown")
    if t == "tool_call":
        args = norm.get("args", {})
        if norm.get("name") == "run_terminal" and "cmd" in args:
            return f"<pre><code>{html.escape(args['cmd'])}</code></pre>"
        return f"<pre><code>{html.escape(json.dumps(args, indent=2))}</code></pre>"

    content = html.escape(str(norm.get("content", "")))
    if t in ("tool_result", "system"):
        lines = content.count("\n") + 1
        label = "system prompt" if t == "system" else "tool output"
        return f"<details><summary>Toggle {label} ({lines} lines)</summary><pre><code>{content}</code></pre></details>"

    return f"<pre class='prose'>{content}</pre>"

def render_html(
    records: list[dict],
    title: str = "Agent Log",
    context_limit: int = 16000,
    timestamps: dict[int, datetime] | None = None,
) -> str:
    cards = []
    total_tokens = 0
    prev_dt: datetime | None = None

    for idx, raw in enumerate(records):
        tok = _approx_tokens(raw)
        total_tokens += tok
        norm = _normalize(raw)
        t = norm.get("type", "unknown")
        bg, accent, label = COLORS.get(t, ("#1f2937", "#9ca3af", t.upper()))

        subtitle = ""
        if norm.get("name"):
            subtitle += f" · <strong>{html.escape(norm['name'])}</strong>"
        if norm.get("status"):
            subtitle += f" ({html.escape(norm['status'])})"

        if timestamps and idx in timestamps:
            curr_dt = timestamps[idx]
            delta = f" (+{(curr_dt - prev_dt).total_seconds():.2f}s)" if prev_dt else ""
            prev_dt = curr_dt
            subtitle += f" · <span>{curr_dt.strftime('%H:%M:%S.%f')[:-4]}{delta}</span>"

        cards.append(f"""
        <div class="card" style="background:{bg}; border-left: 4px solid {accent};">
            <div class="meta">
                <span><strong style="color:{accent}">#{idx} {label}</strong>{subtitle}</span>
                <span class="badge">~{tok:,} tok (cum: {total_tokens:,})</span>
            </div>
            {_render_body(norm)}
        </div>""")

    pct = min(100, round((total_tokens / context_limit) * 100))
    bar_color = "#ef4444" if pct >= 85 else "#f59e0b" if pct >= 70 else "#38bdf8"

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #09090b; color: #e4e4e7; max-width: 960px; margin: 2rem auto; padding: 0 1rem; }}
  .header {{ margin-bottom: 1.25rem; }}
  .bar-bg {{ background: #27272a; height: 8px; border-radius: 999px; overflow: hidden; margin-top: 0.5rem; }}
  .bar-fill {{ background: {bar_color}; height: 100%; width: {pct}%; }}
  .card {{ padding: 0.85rem 1rem; margin-bottom: 0.75rem; border-radius: 6px; }}
  .meta {{ display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 0.5rem; color: #a1a1aa; }}
  .badge {{ background: rgba(255,255,255,0.08); padding: 2px 8px; border-radius: 999px; font-family: monospace; }}
  pre {{ margin: 0; white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, monospace; font-size: 0.85rem; }}
  .prose {{ font-family: system-ui, sans-serif; font-size: 0.95rem; line-height: 1.5; }}
  summary {{ cursor: pointer; color: #93c5fd; font-size: 0.85rem; margin-bottom: 0.4rem; }}
</style></head>
<body>
  <div class="header">
    <h2>{html.escape(title)} ({len(records)} items · ~{total_tokens:,} / {context_limit:,} est. tokens · {pct}%)</h2>
    <div class="bar-bg"><div class="bar-fill"></div></div>
  </div>
  {''.join(cards)}
</body></html>"""

def save_html_logs(
    records: list[dict],
    output_path: str | Path,
    title: str = "Agent Log",
    context_limit: int = 16000,
    reset_timers: bool = False,
) -> Path:
    path = Path(output_path)
    key = str(path.resolve())
    if reset_timers or key not in _TIME_CACHE:
        _TIME_CACHE[key] = {}

    now = datetime.now()
    cache = _TIME_CACHE[key]
    for idx in range(len(records)):
        if idx not in cache:
            cache[idx] = now

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_html(records, title=title, context_limit=context_limit, timestamps=cache),
        encoding="utf-8",
    )
    return path
