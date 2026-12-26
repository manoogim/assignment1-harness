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

Valid JSON format, since all models know it.

### Q3 Your termination rule (Problem 7 (agent_loop)): what does your loop do when the model says it will call a tool (“I’ll look that up”) but writes no call?

I tried adding to the prompt 'Never end your turn by saying something you will do ..' followed by saying what to do instead. But that made it worse, b/c 
several other tests refused to do anying and said they can't answer based on current info.
I considered detecting such answer and nudging the LM to call a tool instead .. but detection would be fragile.
I wanted to avoid nudging and tried to address it indirectly, by preventing it to happen. Namely, I added extra prompt when search docs replied with nothing matched: it said to rephrase the question using synonyms and gave examples. The problem surfaced again, when the agent made tool calls, but format syntax was invalid; this was addressed by adding better feedback on tool error.
Eventually, with running simulations, I added the 'nudge' which once per loop test for empty announcements. The detection is with regex; it is guessing all possible ways to say that something will be done in the future.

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
In the worst case, it will delete old, small messages. This tier was never triggered in testing.

### Q7 What is there? Does it make sense to store as a memory? Is anything missing that would have been useful to remember?
- In memory-my-team it correctly remembered the team name, which helped answer the next question 'who manages my team' without needing to call ask_user. 
It also remembered location is Rotterdam - it would be cleaner to treat it as two facts.
- Similarly it knew which spec it was being referred to in memory-the spec
- In memorry-corrected-number, it appended the new info correctly, while keeping the old info. Very many corrections could cause memory file to grow, while kepping a small amount of non-stale info.

From users style of communication it could try to deduce knowledge of user's personality traits; this could potentially help in answering questions.

### Q8 Your approval policy - which calls run without approval in confirm mode, and why is that safe?
Approval is not needed for the following commands:

- ask_user: it would be annoying to ask approval for asking a question
- remember: fact is written in a file within a well controlled environment
- recall, search_docs, read_doc, search_emails, digest, email_qa, read_email: no side effects.


### Q9 sandbox.py: on your machine, what does it stop a command from doing, and what could a command still do?
It can't execute any commands :
- that are not on allow list in sandbox
- that are denied by my deny-rules
- that agent otherwise refuses to run

Commands can do anything that python can do, including: display my env variables, get files from internet, create, modify delete files

### Q10 What limitations do you see in your harness as a whole?

- Lacks comprehensive logging beyond transcript.
- User friendly UI to display context and/or transcript, while running.
 





