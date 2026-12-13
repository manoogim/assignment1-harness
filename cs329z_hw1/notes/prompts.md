uv run pytest tests/test_search_docs.py -m live -s
with clean, short prompt got 18/20, with d18 and d20 failing.
- added code change in search_docs tool when no matches were found -> +2 (d18,d20) but -1 (d06) .. so 19/20
- added 'never narrative' to the prompt ('.. never stop by saying what will you do next..') but made it worse -> -2(d06,d10,d16 refusal regression). Do not add
- added code change id read_doc tool footer message, to call raed_doc if appropriate -> +1 (d06)
- 20/20 confirmed on 2 consecutive runs, openai/gpt-6-luna, Dec 13 2026.