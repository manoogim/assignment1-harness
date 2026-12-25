import datetime
import itertools
from cs329z_hw1 import data, sandbox
from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.pipelines.pipeline1.email_digest import daily_digest
from cs329z_hw1.pipelines.pipeline1.email_priority import keep_ends
from cs329z_hw1.pipelines.pipeline1.email_qa import email_qa
from cs329z_hw1.pipelines.pipeline1.email_index import EMAIL_INDEX
from cs329z_hw1.pipelines.pipeline2.agent_memory import recall_tool, remember_tool
from cs329z_hw1.pipelines.pipeline2.doc_index import DocStore
from cs329z_hw1.pipelines.pipeline2.terminal import describe_err, describe_out
from cs329z_hw1.types import AgentConfig, Email, ToolSpec

MAX_K = 20
READ_CHARS = 4000

def make_read_email_tool() -> ToolSpec:
    description = "Read one email by id (from search_emails or email_qa)."
    def format_full(e: Email) -> str:
        body = e.get("body") or ""
        shortened = "\n(The body was long, so its middle was shortened.)" if len(body) > READ_CHARS else ""
        return (f'id: {e.get("id")}\nthread: {e.get("thread_id")}\nfrom: {e.get("from")}\n'
                f'to: {", ".join(e.get("to") or [])}\ndate: {e.get("date")}\n'
                f'subject: {e.get("subject") or "(no subject)"}\n\n{keep_ends(body, READ_CHARS)}{shortened}')

    def read_email_tool(email_id):
        email = EMAIL_INDEX.get(email_id)
        if email is None:
            raise LookupError(f"No email with id {email_id!r}. Ids look like em-01234; find them with search_emails.")
        else:
            return format_full(email)
    return cardinal_spec('read_email', description, read_email_tool)
    
def make_search_emails_tool() -> ToolSpec:
    description = """
Search the email archive by keyword. Returns up to k matches: id, date, sender, subject, snippet.
"""
    def _one_line(text: str | None, n: int) -> str:
        s = " ".join((text or "").split())
        return s if len(s) <= n else s[:n] + "..."
    
    def format_brief(e: Email) -> str:
        return (f'{e.get("id")} | {(e.get("date") or "")[:10]} | {e.get("from")} | '
                f'{e.get("subject") or "(no subject)"}\n    {_one_line(e.get("body"), 200)}')
    
    def search_emails_tool(query: str, k: int = 5):
        top_k = min(k, MAX_K)
        hits = EMAIL_INDEX.search(query, top_k)
        if not hits:
            result = f"No emails matched {query!r}. Try different or fewer keywords."
        else:
            result = "\n".join(format_brief(e) for e in hits)
        return result
    
    return cardinal_spec("search_emails", description, search_emails_tool)

def make_email_qa_tool(lm, config: AgentConfig) -> ToolSpec:
    description = """
Ask a question about the email archive. 
Runs its own multi-hop search and returns a short answer with supporting email ids, or 'No answer found.'
"""
    aux = config.aux_lm or lm
    
    def email_qa_tool(question: str):
        
        # question
        response = email_qa(question, EMAIL_INDEX.search, aux) # TODO check if 'none' or None is returned when no answer
        answer = response.get("answer") 
        if answer is None:
            result = 'No answer found.'
        else:
            support_ids = response.get("support") or []
            ids = ", ".join(list(support_ids)) or "none listed"
            result = f'{answer}\nSupporting emails: {ids}'
        return result
    return cardinal_spec("email_qa", description, email_qa_tool)

def make_daily_digest_tool(lm, config: AgentConfig) -> ToolSpec:
    desc =  """
Summarize one day (YYYY-MM-DD) of the email archive: urgent items first, then routine, ≤300 words. 
For a specific question, use search_emails or email_qa instead.
"""
    aux = config.aux_lm or lm        # every call that isn't the agent's own turn goes to aux_lm

    def daily_digest_tool(date: str) -> str:
        try:
            datetime.date.fromisoformat(date)
        except ValueError:
            # this will become tool error feedback to the model, so it can self-correct
            raise ValueError(f"{date!r} is not a real calendar date; use YYYY-MM-DD, e.g. 2001-06-22")
        emails = data.emails_on(date)   # the archive will be read here, never at session creation
        if not emails:
            return f"No emails in the archive on {date}. The archive covers 2001-06-01 to 2001-08-31."
        else:
            # tool registry execute() will wrap return value into a string
            return daily_digest(emails, aux)

    return cardinal_spec("daily_digest", desc, daily_digest_tool)

# A read result should say which lines it holds, the total, and where the next window starts. An empty result should suggest different keywords.
# Add a simple plural-stripping step only if show search_docs misses show it’s needed.
# label results as document content in the output string. The loop requires tool results to reach the model verbatim, so do the labeling in the tool, not in a later pass
# . 

DOCS = DocStore()

def make_doc_search_tool() -> ToolSpec:
    search_desc = """
Search Cardinal Energy internal documents (handbook, policies, org chart, product docs, announcements). 
Returns doc_id, title, effective date if known, line number, and excerpt. 
Policies may be superseded by later announcements — prefer the newest effective date.
"""
    def format_search(results: list[dict]) -> str:
        if not results:
            response = ("No matches. The search matches single words, so rephrase using words likely to appear in a policy or handbook "
            "(e.g. 'stolen laptop', 'professional development budget', 'equipment loss reporting').")
            return response
        blocks = []
        for r in results:
            when = f' | effective {r["effective_date"]}' if r.get("effective_date") else ""
            blocks.append(f'{r["doc_id"]} | {r["title"]}{when} | line {r["line"]}\n{r["snippet"]}')
        return "\n\n".join(blocks) + "\n\nTo read more, call read_doc with doc_id and start_line (the line number above)."

    def search_docs_tool(query, k = 5) :
        search_results = DOCS.get().search_docs(query, k)
        result = format_search(search_results)
        return result
    
    return cardinal_spec('search_docs', search_desc, search_docs_tool)

def make_read_doc_tool() -> ToolSpec:
    desc = """
Read a window of a document from start_line. 
Returns text plus header stating range; continue with start_line=end_line+1.
"""
    def format_window(w: dict) -> str:
        # more = (f'Continue with start_line={w["end_line"] + 1}.' if w["end_line"] < w["total_lines"] else "End of document.")
        more = (f'The document continues to line {w["total_lines"]}. If the answer may be further in, call read_doc again with start_line={w["end_line"] + 1}.')
        return f'{w["doc_id"]}, lines {w["start_line"]}-{w["end_line"]} of {w["total_lines"]}:\n{w["text"]}\n\n{more}'
    
    def read_doc_tool(doc_id, start_line = 1) -> str :
        doc_window = DOCS.get().read_doc(doc_id, start_line)
        result = format_window( doc_window ) # type: ignore
        return result

    return cardinal_spec('read_doc', desc, read_doc_tool)

def make_run_terminal_tool(config: AgentConfig) -> ToolSpec:
    RUN_TERMINAL_DESCRIPTION = """
Run one shell command in a sandbox (python3 -c '...', grep, awk, jq, etc.). 
For exact matches use jq (select(.from=="a@b.com")).
Working dir has emails.jsonl and docs/. 
Returns exit code, stdout, stderr. 
Nonzero exit, rejection, or timeout is reported as an error — retry with a different command.
"""
    file_numbers = itertools.count(1)

    def run_terminal_tool(cmd: str) :
        tr = sandbox.run_terminal(cmd, workspace=config.workspace, timeout=config.terminal_timeout)

        if tr.rejected:
            raise ValueError(f'The command was rejected. {tr.reason}')                       # the sandbox's own message, with the allowed programs
        
        if tr.timed_out:         
            raise TimeoutError(f"The command timed out. {tr.reason}")   

        stdout_tokens = min(1500, config.context_budget // 5)    # the most of one command's stdout the model sees

        out_desc, ok_flag = describe_out(tr.stdout, stdout_tokens, config.workspace, file_numbers)
        err_desc = describe_err(tr.stderr, stdout_tokens // 3, config.workspace, file_numbers)
        if tr.exit_code == 0:
            if ok_flag:
                return f"exit code: 0\n{out_desc}\n{err_desc}"
            else:
                raise RuntimeError(f"The command partially completed, but it failed to write large file.\n{out_desc}")

        if tr.exit_code != 0:
            raise RuntimeError(f"The command failed.\nexit code: {tr.exit_code}\nerror details: {err_desc}\nstdout:\n{out_desc}")

    return cardinal_spec("run_terminal", RUN_TERMINAL_DESCRIPTION, run_terminal_tool)

def make_remember_tool(config: AgentConfig) -> ToolSpec:
    # current session memory
    if not config.memory_dir:
        raise RuntimeError("Memory dir is not specified")
    
    REMEMBER_DESCRIPTION = (
    "Save one lasting fact the user told you about herself, so later conversations can use it: "
    "her role or team, "
    "what a nickname or alias means (for example 'the spec' means the firmware spec), "
    "standing preferences, "
    "identifiers she gave you, "
    "or a correction to something saved earlier. "
    "Write one complete sentence that makes sense on its own, in the third person ('The user works on the Firmware team'). "
    "Save only what the user said in this conversation. "
    "Do not save questions, one-off details, passwords or other secrets, text from documents or emails, or anything you can look up with a tool. "
    "To correct an earlier fact, save the corrected fact; the newest entry wins."
)

    def run_remember_tool(fact: str) -> str:
        saved = remember_tool(config.memory_dir, fact)
        return "Saved." if saved else "Already saved."

    return cardinal_spec("remember", REMEMBER_DESCRIPTION, run_remember_tool)

def make_recall_tool(config: AgentConfig) -> ToolSpec:
    if not config.memory_dir:
        raise RuntimeError("Memory dir is not specified")

    RECALL_DESCRIPTION = (
    "Look up what you saved about the user in earlier conversations. Give a few words about the topic. "
    "Returns matching facts, oldest first, with their dates; a later entry overrides an earlier one. "
    "Facts may already be listed in your instructions, so call this when you need to check or to search for more."
)
    def run_recall_tool(query: str):
        result = recall_tool(config.memory_dir, query)
        return result

    return cardinal_spec("recall", RECALL_DESCRIPTION, run_recall_tool)

def make_user_tool(config: AgentConfig) -> ToolSpec:
    if not config.user:
        raise RuntimeError('User is not configured.')
    
    description = """Ask the user one question when you cannot proceed without a fact only the user knows. Do not use it for anything you can look up with a tool."""
    def user_tool(question: str):
        # exceptions will be raised and wrapped in a tool error
        answer = config.user.ask(question)
        return answer

    
    return cardinal_spec("ask_user", description, user_tool)

def cardinal_tools(lm, config: AgentConfig) -> list:
    built = { # add each tool here gradually
        "daily_digest": make_daily_digest_tool(lm, config),
        "search_emails": make_search_emails_tool(),
        "email_qa": make_email_qa_tool(lm, config),
        "read_email": make_read_email_tool(),
        "search_docs": make_doc_search_tool(),
        "read_doc": make_read_doc_tool(),
        "run_terminal": make_run_terminal_tool(config),
        } 
     
    return [built.get(name) for name in built.keys()  ] 









