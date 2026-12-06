import datetime
import threading
from typing import Any

from cs329z_hw1 import data, sandbox, sandbox_windows
from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.pipelines.pipeline1.bm25 import BM25Index, bm25_search
from cs329z_hw1.pipelines.pipeline1.email_digest import daily_digest
from cs329z_hw1.pipelines.pipeline1.email_qa import email_qa
from cs329z_hw1.pipelines.pipeline1.email_index import EMAIL_INDEX
from cs329z_hw1.types import AgentConfig, ToolSpec

def _wip_tools(name: str):
    def fn(**kwargs):
        raise NotImplementedError(f"{name} is not built yet")
    return fn

def make_read_email_tool() -> ToolSpec:
    description = 'Fercher email from archive, given email_id'
    def read_email_tool(email_id):
        email = EMAIL_INDEX.get(email_id)
        return email
    return cardinal_spec('read_email', description, read_email_tool)
    
def make_email_qa_tool(lm, config: AgentConfig) -> ToolSpec:
    QA_DESCRIPTION = (
        'Answers a question from the emails archives, and returns a short answer or "none" if it could not answer the question.'
    )
    aux = config.aux_lm or lm
    
    def email_qa_tool(question: str):
        
        # question
        result = email_qa(question, EMAIL_INDEX.search, aux)
        answer = result.get('answer') or 'none'
        return answer
    return cardinal_spec("email_qa", QA_DESCRIPTION, email_qa_tool)

def make_search_emails_tool() -> ToolSpec:
    SEARCH_DESCRIPTION = (
        "Search the email archive for messages matching a query. "
        "Return at most k (default 5) email summaries, highest first. "
        "The query is a string that may contain keywords, phrases, or boolean operators."
    )

    def search_emails_tool(query: str, k: int = 5):

        result = EMAIL_INDEX.search(query, k)
        return result
    
    return cardinal_spec("search_emails", SEARCH_DESCRIPTION, search_emails_tool)

def make_daily_digest_tool(lm, config: AgentConfig) -> ToolSpec:
    DIGEST_DESCRIPTION =  (
    "Summarize one day of the email archive: urgent items first, then routine updates, at most 300 words. "
    "date is YYYY-MM-DD. For a question about one topic or person, use email_qa or search_emails instead."
)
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

    return cardinal_spec("daily_digest", DIGEST_DESCRIPTION, daily_digest_tool)

def cardinal_tools(lm, config: AgentConfig) -> list:
    built = { # add each tool here gradually
        "daily_digest": make_daily_digest_tool(lm, config),
        "search_emails": make_search_emails_tool(),
        "email_qa": make_email_qa_tool(lm, config),
        "read_email": make_read_email_tool()
        }       
    return [built.get(name) or cardinal_spec(name, f"{name} (not built yet)", _wip_tools(name)) for name in CARDINAL_TOOLS] 

# def make_user_tool(config: AgentConfig) -> ToolSpec:
#     user_tool = ToolSpec(name="ask_user", description="A tool that allows the model to ask the user for help.", parameters={},fn= lambda x: None)
#     return user_tool

# def make_terminal_tool(config: AgentConfig) -> Any:
#     def run_terminal_tool(cmd: str):
#         result = sandbox.run_terminal(cmd, workspace=config.workspace, timeout=config.terminal_timeout)
#         ...
#     return run_terminal_tool





