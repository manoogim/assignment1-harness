### Q1 What does retriever bm25 got wrong?

We get wrong results from bm25 when we use query terms that are synnonyms of the actual terms that bm25 indexed.
Specific example is d18, about stolen laptop, that search_docs couldn't resolve based on the general prompt. Keywords 'equipment theft' would work better.
Addressed by code change in search_docs: 
```
rephrase using words likely to appear in a policy or handbook "
            "(e.g. 'stolen laptop', 'professional development budget', 'equipment loss reporting')
```

But that negatively affected d06: 'On what date will version 1 of the GridLens API be shut down?', likely b/c that phrase that was added is very specific to policy,
whereas the topic in d06 is non-policy. I tried rephrasing it to be more general and applicable to all topics, but it didn't help d18 and d20. So I kept it.

### Q2 Your tool-call protocol (Problem 6 (tool_protocol)): describe the format you settled on and what led you to it.

Valid JSON formal, since all models know it.

### Q3 Your termination rule (Problem 7 (agent_loop)): what does your loop do when the model says it will call a tool (“I’ll look that up”) but writes no call?

I tried adding to the prompt 'Never end your turn by saying something you will do ..' followed by saying what to do instead. But that made it worse, b/c 
several other tests refused to do anying and said they can't answer based on current info.
I considered detecting such answer and nudging the LM to call a tool instead .. but detection would be fragile.
So I ended up addressing it indirectly, by preventing it to happen. That means, I added extra prompt when search docs replied with nothing matched: it said to rephrase the question using synonyms and gave examples.

### Q4 Your search tool (Problem 9 (search_docs)): how do you choose the snippet a search result shows, and the window a read returns

*Snippet* design:
We are showing middle part of the doc, since the search term is most likely to be found in the central part of the doc.
We are building the snippet subject to max number of tokens (150), and also min number of tokens to satisfy overlap with the search terms of 4 shared tokens, choosen as a generous 12 tokens.

*Window size* design: 
This is the piece of text that the model needs for answering properly, so we are compromising between completeness (i.e. make the window large enought to contain meaningful info) and attention (i.e. not too large to cause needle to be lost in the stack, which can happen with 1000+ tokens). We are also respecting enforceable limit of 6000 tokens per conversation.
The avergae paragraph size is 200-300 tokens. I choose 800 chars, or approx 200-300 tokens.
Constraint: with 6000 enforced token limit per conversation, can we support sufficient number of window reads?
From observation, average search result contributes 500 tokens to the token budget, then number of reads is (6000 - 500) / 800 = approx 7.


### Q5 Your terminal observation policy (Problem 10 (terminal)): what does the model see when a command prints far more than fits?

Ideally we will show entire stdout, and stderr, but if it doesn't fit then the useful snippet will vary with the command.
Commands that produce large outputs are python, python3, cat, echo, and the snippet will include start lines and end lines, with missing content in the middle.
If other shapes are better suited for other commands, we would make the build logic aware of the command.
In any case, the model is shown a header before the snippet. The header consist of name and location of the file with the full content, total number of lines, size, and how to show it.
In case it fails to write stdout (ex: disk space) we append additional note saying so, but we do not change exit code.
In case of stderr we do not mention failure to write, since it would add limitted utility when already in the error trajectory.

Size of stdout is chosen as 1500 as a fraction of the model's context, to accommodate several terminal tool calls to fit.
Constraint to one fifth of the configured context budget is forward looking when context budget is smaller.
Size of stderr is chosen to be 1/3 of stdout, b/c it is typically stack traces and brief diagnostics.

### Q6 Your compaction policy (Problem 11 (compaction)): how does it work? What goes first, and what do you never let go of?

*Invariants:*
- For every model call: `count_message_tokens(messages) <= config.context_budget`
- Current user message is always included
- Transcript is never compacted - only messages

*When and what to compact?*
- Trigger compaction when the next call is close to budget within 85%
- Tier 1: truncate non-user messages by clipping the middle (60 tokens each); so assistant messages and tools go away first; if this brings us within 75% of the budget, we use it and do not go to tier 2.
- Tier 2: call aux lm to replace user messages with their summary. Prompt instructs to preserve things that must never be compacted away (i.e. 'every email id, doc id, file name, person, date, project and other identifier')
- Tier 3: If tier-2 didn't bring it within budget, last resort is to further shrink all non-user messages by clipping them to half of their size, until the budget fits.
Ifn the worst case, it will delete old, small messages


