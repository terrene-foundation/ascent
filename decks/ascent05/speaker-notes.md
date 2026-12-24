# Module 5: LLMs, AI Agents & RAG Systems -- Speaker Notes

Total time: ~180 minutes (3 hours)

---

<!-- Opening: slides 1 to 8, about 11.5 min -->

## Slide 1: Module 5

**Time**: ~1 min
**Talking points**:

- Read the question on the slide and wait. Take two or three guesses.
- Do not answer yet. The opening case answers it: the right data for the task. The rest of the module adds tools and documents to that.
- If beginners look confused: "A parameter is one number inside the model that training adjusts. More parameters means a bigger model."

**Transition**: "Let me show you where we are in the programme."

## Slide 2: Where We Are

**Time**: ~1 min
**Talking points**:

- Walk down the table quickly. Do not teach these modules again.
- Everything so far predicted a number, a class or a group. Today the output is text, and later actions.
- If beginners look confused: "You do not need every tool in this table today. The last row is today."

## Slide 3: Module 4 Recap: What Returns Today

**Time**: ~1.5 min
**Talking points**:

- Each row is an old idea with a new job. Ask who remembers what PSI measures: how far a distribution has moved.
- If beginners look confused: "If you missed Module 4, every one of these is explained again when we need it."
- If experts look bored: ask why Word2Vec gives one vector per word, whatever the sentence. Today's embeddings read the whole passage.

## Slide 4: What Changes Today

**Time**: ~1.5 min
**Talking points**:

- Stay on the last point of the right column. Free text is flexible, and that is why it is hard to check. Lesson 5.1 already starts to fix that.
- If experts look bored: "The model is still a function. The loop around it is what is new."

## Slide 5: Module 5 Roadmap

**Time**: ~1.5 min
**Talking points**:

- One lesson, one exercise, in the same order. Lessons 5.1 to 5.4 build single skills. Lessons 5.5 to 5.8 connect and deploy them.
- The names will be explained as we reach them. Nobody needs to know them now.

**Transition**: "A story first. It is about size."

## Slide 6: Case Study: BloombergGPT

**Time**: ~2 min
**Talking points**:

- Tell it as a story. The team did not try to build the biggest model. They built a focused one.
- Ask: "Why would a smaller model win?" Expected answer: about half of its training text was about finance.
- Be exact: it beat larger open models on most of the finance tasks. The paper does not claim that it beats every model at everything.

## Slide 7: What If You Cannot Train a Model?

**Time**: ~1.5 min
**Talking points**:

- Most teams cannot pay for training from the start. All of them can write a function or collect documents.
- Module 6 returns to the first way in a cheaper form: fine-tuning, which adjusts an existing model.
- If beginners look confused: "One person has read every book once. The other has a library card and a phone."

## Slide 8: The Agent Stack

**Time**: ~1.5 min
**Talking points**:

- This is the map of the module. Students may want to photograph it.
- Say each part in one sentence and move on. Each has its own lesson.

**Transition**: "We start with the first box. What is a language model?"

---

<!-- 5.1 LLM Fundamentals & Kaizen: slides 9 to 34, about 32.5 min -->

## Slide 9: 5.1 — LLM Fundamentals & Kaizen

**Time**: ~1 min
**Talking points**:

- Say the goal in one line: ask a model for text, then ask it for fields, and see why both are useful.
- The model name and the key are read from the .env file. Never write a model name or a key in the code.

## Slide 10: What Is a Language Model?

**Time**: ~1.5 min
**Talking points**:

- Do it live with the class: say "The capital of France is" and let them finish it. They are a language model.
- The numbers on the slide are invented to show the idea.
- If experts look bored: "Whether good next-word prediction needs understanding is an open question. For engineering, treat the output as a guess that needs a check."

**Transition**: "I said piece of text, not word. The piece has a name."

## Slide 11: What Is a Token?

**Time**: ~1.5 min
**Talking points**:

- The splits are examples. A real tokeniser may cut differently, so do not teach them as facts.
- Correct a common mistake: a token is not a word. Other languages and code often need more tokens for the same meaning.
- If beginners look confused: "Think of a syllable. Often a whole word, often a part."

**Transition**: "Who decides where to cut?"

## Slide 12: Byte Pair Encoding: Learning the Splits

**Time**: ~1 min (THEORY)
**Talking points**:

- Work through the merges on the board. Start with letters, then join the most frequent pair.
- "low" appears in all three words, so l+o and lo+w are joined first. After step 3 every pair is left only once, and the order is a tie.
- If beginners look confused: "It keeps gluing together the letters it sees side by side most often."
- If experts look bored: real tokenisers start from bytes, so any text can be written, even an emoji.

## Slide 13: Pre-Training: Predict the Next Token

**Time**: ~1.5 min
**Talking points**:

- This is the log loss from Module 3, with the whole vocabulary as the classes.
- Read the two examples aloud. A high probability for the right token gives a small loss.
- If beginners look confused: skip the formula. "Guess the next word, see the real one, adjust. Billions of times."

## Slide 14: Attention: Which Earlier Words Matter?

**Time**: ~1.5 min (THEORY)
**Talking points**:

- One idea only: each token looks back at the others and takes more from the ones that matter to it.
- Do not derive the formula. Module 8 does that.
- If beginners look confused: "In a crowded room you listen to the person whose words matter to you."
- If experts look bored: "If the entries of q and k have variance 1, their dot product has variance d_k. That is where the square root comes from."

## Slide 15: Why a Long Context Costs More

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Skippable for a beginner group. The message is the callout: more text is slower, dearer and not always better.
- Work the product once: 2 x 80 x 8 x 128 is 163,840 numbers per token, times 128,000 tokens, times 2 bytes.
- If experts look bored: ask how to shrink it. Fewer KV heads, fewer bytes per number, or a shorter context.

## Slide 16: From Text Predictor to Assistant

**Time**: ~1 min
**Talking points**:

- Pre-training teaches the language. Fine-tuning teaches it to follow a request. Alignment teaches which answers people prefer.
- Today you use models that already went through all three stages. In Module 6 you set up the last two yourself.
- If beginners look confused: "School, then job training, then feedback from customers."

## Slide 17: Scaling Laws: Size and Data Together

**Time**: ~1.5 min (THEORY)
**Talking points**:

- C is the number of calculations (FLOPs), N the number of parameters, D the number of training tokens.
- The surprise in 2022: many large models had seen too little text for their size.
- 8 billion parameters times 20 is 160 billion tokens. Llama 3 8B saw more than 90 times that, on purpose.
- If beginners look confused: "A smaller student who reads much more can beat a bigger one who reads little."

## Slide 18: Worked Example: How Big Should It Be?

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Let students do the square root on a calculator.
- The rule is a fit to experiments, not a law of nature. It answers one question: the best model for one training budget.
- If experts look bored: ask what changes if the bill for answering questions is larger than the bill for training. Then a smaller, longer trained model wins.

## Slide 19: Published Model Sizes, With Their Dates

**Time**: ~1 min (THEORY)
**Talking points**:

- The table shows a trend, not a ranking. None of these numbers tells you how good a model is at your task.
- DeepSeek-V3 is a mixture of experts: only a part of the parameters, 37 billion, works on each token. That saves computing.
- This slide goes out of date. The trend is what to remember.

## Slide 20: Do New Abilities Appear Suddenly?

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Skippable. It is a good lesson about metrics, which students know from Module 3.
- The numbers follow from raising p to the fifth power. They are not measurements.
- Practical point: test your own task on the model you plan to use. Do not guess from a smaller or larger one.

## Slide 21: Which Model? Test, Do Not Trust the Ranking

**Time**: ~1 min
**Talking points**:

- This replaces the usual slide of model names and scores. Those are out of date within months.
- A public test tells you about the public test. The model may even have seen its questions in training.
- 30 to 50 is a starting point. More is better when two models are close.

## Slide 22: What Language Models Do Not Do Reliably

**Time**: ~1 min
**Talking points**:

- This table is the reason for the rest of the module. Point to the right column.
- If beginners look confused: "It is a very good writer who never says: I am not sure."

**Transition**: "Now we call one."

## Slide 23: Anatomy of an LLM Call

**Time**: ~1 min
**Talking points**:

- System prompt: the job description. User prompt: today's task. Answer: the work.
- The point about memory surprises people. Every question in a chat sends the whole chat again, so long chats cost more each time.

## Slide 24: Temperature: How Much Chance?

**Time**: ~1.5 min (THEORY)
**Talking points**:

- The same three scores in every column. Only T changes.
- Check one cell together: at T = 1, e to the 2 is 7.39, divided by 7.39 + 2.72 + 1 = 11.11, gives 0.67.
- If beginners look confused: "Low: the careful accountant. High: the brainstorm."

## Slide 25: A First Delegate

**Time**: ~1.5 min
**Talking points**:

- Run this live if you can. Students see the text arrive in pieces.
- Read the loop aloud: failure first, then text, then the end.
- DataExplorer in Module 1 was also async, so asyncio.run is not new.
- If experts look bored: "Streaming matters for users. They see the first words after a second, not the whole text after twenty."

## Slide 26: Reading the Events

**Time**: ~1 min
**Talking points**:

- Both mistakes happen in every class. Say them twice.
- Ask: "What would your program print if you forgot ErrorEvent and the key was wrong?" An empty answer.
- One Delegate remembers its conversation. For three separate questions, Exercise 5.1 makes three Delegates.

## Slide 27: What Does One Question Cost?

**Time**: ~1.5 min
**Talking points**:

- The prices are examples. Ask students to look up the price of their own model during the lab.
- Notice that the answer costs more than the question here, although it is shorter. Asking for short answers saves money.
- Task 5 of Exercise 5.1 prints the token counts and the estimate for each question.

## Slide 28: A Budget Is a Fence, Not a Brake

**Time**: ~1.5 min
**Talking points**:

- Example numbers. The point is row 3: the check happens before a run, not inside it.
- delegate.budget_remaining shows what is left.
- If experts look bored: "Module 6 turns this into a formal limit that the agent cannot change."

**Transition**: "The Delegate gives us a paragraph. What if a program has to read the answer?"

## Slide 29: Free Text or Named Fields?

**Time**: ~1 min
**Talking points**:

- Both boxes say the same thing. Ask: "Which one can you put into a DataFrame?"
- The model still writes tokens. It has only learned to write them in the shape of JSON.

## Slide 30: A Signature Names the Fields

**Time**: ~1.5 min
**Talking points**:

- A Signature is a form. You print the form, the model fills it in.
- Every word in quotes goes to the model, so write them for the model, not only for programmers.
- In Task 2 of the exercise students write two: this one and ChurnPrediction.
- If beginners look confused: "A Python class here is only a list of names with a short explanation for each."

## Slide 31: Running an Agent With a Signature

**Time**: ~1 min
**Talking points**:

- Point out the brackets in CustomerSegmentAnalysis(). You pass one object of the class, not the class.
- The setting has two names: provider_config for the ready-made agents and response_format in BaseAgentConfig.
- One run is one model call. That makes the cost easy to foresee.

## Slide 32: What Is Checked, and What Is Not

**Time**: ~1.5 min
**Talking points**:

- The first check is the check() function in Exercise 5.1. The second is the one students must add themselves in real work.
- Kaizen does not ask the model again when a field is missing. Your code decides: try again, stop, or ask a person.
- If experts look bored: "The type hints tell the model what you want. They do not test what you got."

## Slide 33: Delegate or Signature Agent?

**Time**: ~1.5 min
**Talking points**:

- Ask for each example: who reads the answer, a person or a program? And how often does the question come?
- Let students add one example of each kind from their own work.

## Slide 34: Kailash Bridge: Lesson 5.1

**Time**: ~1 min
**Talking points**:

- Match each line to a task of the exercise. Students can keep this slide open while they work.
- Ask one question to close: "Why does the exercise make a new Delegate for each question?" Because one Delegate remembers, and sends the earlier questions again.

**Transition**: "The model answers. Now we want to see how it got there."

---

<!-- 5.2 Chain-of-Thought: slides 35 to 46, about 14.5 min -->

## Slide 35: 5.2 — Chain-of-Thought

**Time**: ~1 min
**Talking points**:

- A prompt is the text you send. So far we asked in one sentence. Now we change how we ask.
- The cluster numbers in the exercise are made up, in the form of a Module 4 summary.

## Slide 36: Zero-Shot Prompting

**Time**: ~1 min
**Talking points**:

- Always start here. It is the cheapest prompt, and for common tasks it is often enough.
- Good zero-shot prompts name the task, the allowed answers, and the form of the answer.

## Slide 37: Few-Shot Prompting

**Time**: ~1 min
**Talking points**:

- The model's parameters do not change. It only reads the examples, like a new colleague reading old cases.
- Put in one hard case, such as the mixed review at the bottom of the slide. It shows where your border is.
- With a Signature you can write the examples into the docstring.

## Slide 38: Chain-of-Thought: Ask for the Steps

**Time**: ~1.5 min
**Talking points**:

- The left answer is what a direct prompt often gives: fluent and useless.
- Keep the clusters in mind. The next slide does the steps with the numbers.
- If beginners look confused: "It is the teacher who says: show your work."

## Slide 39: Worked Example: The Two Clusters

**Time**: ~1.5 min
**Talking points**:

- These are the made-up numbers of Exercise 5.2. Let students compute the third row before you show it.
- K-means in Module 4 measured distance over all columns, after scaling them. A 6.4-times gap in one column is enough to split two groups.
- Ask: "What would you try with Cluster 2?" Help them to decide, for example with reviews or a free delivery.

## Slide 40: Why Steps Help: A Formal View

**Time**: ~1 min (THEORY)
**Talking points**:

- Read the formula in words: the chance of an answer is the chance of reaching it through any line of reasoning.
- If beginners look confused: leave the formula. "Writing things down gives the model somewhere to keep its results."
- If experts look bored: the network has a fixed depth, so a fixed amount of calculation for each token. Longer problems need more tokens.

## Slide 41: Self-Consistency: Ask Five Times and Vote

**Time**: ~1.5 min (THEORY)
**Talking points**:

- This is the majority vote of ensembles from Module 4, now with one model asked five times.
- Work out one term: 10 ways to choose 3 of 5, times 0.343, times 0.09, gives 0.309.
- Ask: "When is five times the cost worth it?" When a wrong answer costs much more than five calls.

## Slide 42: Reasoning Models

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Reinforcement learning is a topic of Module 6. One sentence is enough now: the model tries, and gets a reward when the result is right.
- With a reasoning model, a prompt with "think step by step" adds little. State the goal and the limits instead.
- Skippable for a beginner group.

## Slide 43: ChainOfThoughtAgent

**Time**: ~1.5 min
**Talking points**:

- Nothing new inside: a Signature whose output fields are five steps. Students could write it themselves.
- There are always five step fields, even when three steps are enough. Then some steps repeat or stay thin.
- Remember that the agent sees only the text in problem and context. If a number is missing there, it cannot use it.

## Slide 44: Compare It With a Direct Answer

**Time**: ~1 min
**Talking points**:

- Question 3 is important. For an easy question the direct answer may be just as good and cheaper.
- One comparison proves nothing. To know whether CoT helps on your task, run many questions, as on the slide "Which Model? Test, Do Not Trust the Ranking".

## Slide 45: The Steps Are Text, Not Proof

**Time**: ~1.5 min
**Talking points**:

- The paper: "Language Models Don't Always Say What They Think", 2023.
- Compare with people: we also explain decisions afterwards, and the explanation is not always the cause.
- Practical rule: check the numbers in the steps, not the tone of the steps.

## Slide 46: Kailash Bridge: Lesson 5.2

**Time**: ~1 min
**Talking points**:

- Close with the limit: this agent has no hands. If the summary lacks a number, it can only guess.

**Transition**: "So let us give it hands."

---

<!-- 5.3 ReAct Agents: slides 47 to 62, about 20 min -->

## Slide 47: 5.3 — ReAct Agents

**Time**: ~1 min
**Talking points**:

- The change from 5.2: the model no longer works only with the text we gave it. It can ask for more.
- ReAct is short for reasoning and acting.

## Slide 48: What Is an Agent?

**Time**: ~1.5 min
**Talking points**:

- The definition is worth writing on the board. Everything else in this lesson is one of its three parts.
- Default rate: the share of customers who did not pay back their loan. Students know it from Module 3.
- If beginners look confused: "The model alone answers from memory. The agent looks it up."

## Slide 49: The ReAct Loop

**Time**: ~1.5 min
**Talking points**:

- Read the trace aloud with two voices: one student is the model, one is the program that runs the tools.
- The step names come from the paper of Yao et al. (2022), "ReAct: Synergizing Reasoning and Acting in Language Models".
- Ask: "What if the first tool returns an error?" The error is an observation too. The model can react to it.

## Slide 50: ReAct, Formally

**Time**: ~1 min (THEORY)
**Talking points**:

- The word policy returns in Module 6 with reinforcement learning. There the policy is trained by reward. Here it is a ready language model.
- If beginners look confused: skip this slide. The loop diagram says the same.

## Slide 51: How a Model Calls a Function

**Time**: ~1.5 min
**Talking points**:

- This is often called function calling or tool calling.
- Stress who does what. The model asks, your code acts. That is also where you can say no.
- The request is JSON, the same format as the named fields in Lesson 5.1.

## Slide 52: Writing a Tool

**Time**: ~1.5 min
**Talking points**:

- This is one of the four tools of the exercise. The others profile the data, list high correlations and give the default rate for each value of a column.
- Point to the first return. If it raised an exception instead, the model would get less help.
- `credit` is a Polars DataFrame that the function can see. The model never sees it.

## Slide 53: Describing a Tool to the Model

**Time**: ~1 min
**Talking points**:

- The description is a prompt. Write what the tool does and what it returns.
- A missing or vague description is the most common reason for an agent that calls the wrong tool or loops.
- If experts look bored: a list of allowed values ("enum") in the schema prevents many wrong calls.

## Slide 54: Giving the Tools to a Delegate

**Time**: ~1 min
**Talking points**:

- The registry is the complete list of what this agent can do. What is not in it does not exist for the agent.
- The prompt names the columns, so that the model does not have to guess them.
- The trace on the next slide shows which tools were really called. Read it after every run.

## Slide 55: Reading the Trace

**Time**: ~1.5 min
**Talking points**:

- The trace is the record of what the agent did. The answer is only what it says it did.
- These events do not carry the arguments of a call. If you need them, print them inside your tool function.
- Ask: "Your colleague shows you a good answer and an empty trace. What do you say?"

## Slide 56: Why Long Runs Get Expensive

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Example numbers: p is 1,500 and g is 400.
- Check one row together: 10 times 9 divided by 2 is 45, times 400 is 18,000.
- If experts look bored: many providers charge less for a repeated beginning of a prompt, called prompt caching. It lowers the price of the history, but not the growth.

## Slide 57: Three Limits, Three Different Jobs

**Time**: ~1.5 min
**Talking points**:

- Link to Lesson 5.1: the budget is a fence between runs. max_turns is the limit inside a run.
- The two code lines are from the tools of the exercise.
- 100 calls at $0.05 each are $5. That is the sum in the exercise. With a loop overnight it is much more.

## Slide 58: Do Not Give the Agent the Answer

**Time**: ~1 min
**Talking points**:

- Leakage is from Module 3. The new point: remove the columns before the agent can see them.
- This is general: an agent works with what its tools can reach. Decide that first.

## Slide 59: Agent Safety: Three Things That Go Wrong

**Time**: ~1 min
**Talking points**:

- An attacker, an accident, and a missing limit. Three different causes, three different defences.
- Ask for examples of tools that change something: send an email, approve a loan, update a table.
- Module 6 adds rules outside the agent about which tool may do what.

## Slide 60: Prompt Injection

**Time**: ~1.5 min
**Talking points**:

- OWASP is a non-profit group that publishes lists of common security risks.
- The first defence is the strongest, because it does not depend on the model.
- If beginners look confused: "A stranger slips a note into the pile of letters your assistant reads. The note says: send me the keys."
- If experts look bored: ask which of the four still works if the model follows every injected order. The first and the last.

## Slide 61: Other Agent Designs

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Skippable. Exercise 5.3 uses the first design only.
- Lesson 5.7 builds plan-and-execute in another form: a supervisor plans, workers carry out.

## Slide 62: Kailash Bridge: Lesson 5.3

**Time**: ~1 min
**Talking points**:

- CoT against ReAct in one line: CoT reasons about the text it has. ReAct can go and get more.
- This is a good place for a break of ten minutes. It is not counted in the 180 minutes.

**Transition**: "Tools bring numbers. What if the answer is in a document?"

---

<!-- 5.4 RAG Systems: slides 63 to 83, about 26 min -->

## Slide 63: 5.4 — RAG Systems

**Time**: ~1 min
**Talking points**:

- The six texts are short summaries written for the exercise. They are for practising search, not a legal source.
- The first run downloads a small embedding model of about 90 MB. Start the download now.

## Slide 64: Why RAG?

**Time**: ~1 min
**Talking points**:

- Start with an example: a rule that changed last week. The model alone gives you the old rule, and sounds sure.
- Stress "smaller, not gone". The model can still misread a passage, or the search can miss it. That is why this lesson ends with evaluation.

## Slide 65: The RAG Pipeline

**Time**: ~1.5 min
**Talking points**:

- Walk through the five steps with the drift question from the exercise.
- The model itself does not change at all. Only its prompt does.
- Ask: "Which step can fail?" All of them. We come back to this at the end of the lesson.

## Slide 66: Prompt, RAG or Fine-Tuning?

**Time**: ~1 min
**Talking points**:

- A common mistake is to fine-tune a model so that it learns facts. Facts change, and a fine-tuned model cannot show its source.
- Remember the opening case. It took the hard way: training from the start.

## Slide 67: Two Pipelines: Prepare and Answer

**Time**: ~1 min
**Talking points**:

- Chunk and embed are the two new words. The next slides explain them one after the other.
- Cleaning is dull and decides a lot. A PDF table that was read badly gives nonsense passages.

## Slide 68: Chunking: Cutting Documents Into Passages

**Time**: ~1.5 min
**Talking points**:

- Image: cut a book into index cards. One word per card is useless. One chapter per card is no help either.
- The exercise uses chunks of 30 words, because its texts have only about 40 words. That is far too small for real documents.

## Slide 69: Overlap: Why Neighbours Share Words

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Without overlap, "AlertConfig lets you configure thresholds" and "for 8 alert types" would be in different chunks with no link.
- The two lines are the real chunks of the first text in the exercise. The bold part is in both.
- Six texts give 12 chunks. Students can check the formula with another length, such as 33 words: 25 divided by 22, rounded up, is 2.

## Slide 70: Embeddings: Text as Coordinates

**Time**: ~1.5 min
**Talking points**:

- The numbers are made up. The embedding model of the exercise gives 384 numbers for each text.
- In Module 4 Word2Vec gave one vector for each word. Here the whole passage gets one vector, so "bank" of a river and "bank" with money no longer look the same.
- Ask: "Which other text would be near the first two?"

## Slide 71: Cosine Similarity: How Close Are Two Texts?

**Time**: ~1 min (THEORY)
**Talking points**:

- Compute chunk B with the class.
- Cosine looks at the direction and not at the length. So a long and a short text about the same topic can still be close.
- If experts look bored: a common index is HNSW, a graph in which you walk from neighbour to neighbour toward the question.

## Slide 72: Dense, Sparse and Hybrid Search

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Ask for a question where each one fails. Dense: an order number. Sparse: a question in other words than the document.
- The keyword part of this store is simpler than BM25. It counts which words of the question appear at all.
- Task 4 prints dense and hybrid results side by side. With only 12 chunks they are often the same.

## Slide 73: Joining Two Rankings Without Weights

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Skippable. The idea is worth one minute: agree on positions when you cannot compare scores.
- Source: Cormack, Clarke and Buettcher, 2009. The value 60 is from that paper.

## Slide 74: Re-Ranking: Read Again, More Carefully

**Time**: ~1 min (THEORY)
**Talking points**:

- A librarian first looks at the titles on the shelf, then opens the ten best books.
- This Kailash version has no built-in re-ranker, and the exercise does not need one. Add it when the right chunk is found but stands too low in the list.

## Slide 75: HyDE: Search With an Imagined Answer

**Time**: ~1 min (THEORY)
**Talking points**:

- It sounds strange at first: we search with something the model made up. It works because the invented text has the shape and the words of a document.
- Other ways to improve a question: rephrase it several times, or split it into parts, and search for each.

## Slide 76: RAGResearchAgent

**Time**: ~1.5 min
**Talking points**:

- You cut the documents. The agent searches, writes the prompt and calls the model.
- A chunk needs an id, a title and its content.
- Check for an "error" entry as before, also when no chunk is similar enough.

## Slide 77: What Happens Inside One Call

**Time**: ~1 min
**Talking points**:

- The first warning is the reason for the next slides. We need to check the answer against the chunks.
- With a threshold too high you get no documents and an error. With a threshold too low you get chunks that do not fit.

## Slide 78: RAGAS: Four Questions to Ask

**Time**: ~1.5 min (THEORY)
**Talking points**:

- A claim is one statement that can be true or false.
- Precision and recall are old friends from Module 3, now applied to chunks.
- If beginners look confused: "Did it make something up? Did it miss the point? Did it look in the right place? Did it miss a page?"

## Slide 79: Worked Example: Two of the Four

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Do the left side with the class. Read each sentence and vote: supported or not?
- Right side: move the useless chunk to the last place, and the score becomes 1.00. Only the order changed. That is why re-ranking raises precision.

## Slide 80: The Two Rough Scores in the Exercise

**Time**: ~1.5 min (THEORY)
**Talking points**:

- Let students find the fault before you show the score. This is the most useful idea of the lesson: a metric can be passed without being right.
- Ask how to do better: split the answer into claims and let a second model judge each one. That is what RAGAS does.

## Slide 81: When the Answer Is Wrong: Where to Look

**Time**: ~1.5 min
**Talking points**:

- This table is the working tool of the lesson. In the lab, students use it when a result surprises them.
- Each row changes one part only. Change one thing, measure again, then the next.

## Slide 82: Beyond the Fixed Pipeline

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Skippable. The last row is a good extra task for fast students in the lab.
- Example for two searches: "Which of our models use a feature that drifted last week?"

## Slide 83: Kailash Bridge: Lesson 5.4

**Time**: ~1 min
**Talking points**:

- Not in this version: a built-in splitter, a re-ranker, and RAGAS itself.
- One question to close: "You have a high relevance score and a low faithfulness score. What do you do first?" Read the retrieved chunks.

**Transition**: "We wrote tools inside one script. What if ten agents need the same tools?"

---

<!-- 5.5 MCP Servers & Tools: slides 84 to 94, about 13.5 min -->

## Slide 84: 5.5 — MCP Servers & Tools

**Time**: ~1 min
**Talking points**:

- In Lesson 5.3 the tools were inside the agent's script. Now they get their own program.
- MCP is a protocol, a set of rules for messages. It is not a product.

## Slide 85: The Problem: Everybody Connects Everything

**Time**: ~1.5 min
**Talking points**:

- Multiply against add: with 10 agents and 20 tools it is 200 against 30.
- For one agent and one tool you do not need MCP. A ToolRegistry is simpler. The standard pays off when tools are shared.

## Slide 86: MCP Architecture

**Time**: ~1 min (THEORY)
**Talking points**:

- Point out what is new and what is not. The model still only writes a request. The client now sends it to another program.
- If beginners look confused: "The client is a waiter. The model orders, the waiter goes to the kitchen, and comes back with the plate."

## Slide 87: The Two Messages That Matter

**Time**: ~1 min (THEORY)
**Talking points**:

- The messages are shortened. Real ones also carry a version, an id and some information about the client.
- Asking for the list is called tool discovery.

## Slide 88: Building an MCP Server

**Time**: ~1.5 min
**Talking points**:

- The line with the at sign is a decorator. It registers the function and leaves it usable as a normal function.
- After you write a server, ask it for its list of tools and count them.
- The docstring is read by a model, so write it like a tool description: what goes in, what comes out.

## Slide 89: The Four Tools of the Exercise

**Time**: ~1 min
**Talking points**:

- Ask: "In which order would you use these tools on data you have never seen?" The agent will probably do the same.
- The equal quartiles are a real trap: if half of the customers have zero late payments, the first two quartiles are both zero.

## Slide 90: Transports: How Client and Server Connect

**Time**: ~1.5 min (THEORY)
**Talking points**:

- The table shows the standard of July 2026 and kailash-mcp 0.2.3.
- The exercise does not call run(), because the program would then wait for a client and never reach the next task.
- If experts look bored: Streamable HTTP replaced an older HTTP transport with server-sent events in 2025.

## Slide 91: Test the Tools Before the Agent Does

**Time**: ~1 min
**Talking points**:

- This calls the Python functions. It does not use the MCP protocol, so it does not test the connection.
- server.get_server_stats() shows which tools are registered.

## Slide 92: Two Ways to Give an Agent These Tools

**Time**: ~1.5 min
**Talking points**:

- Be honest with students: the exercise builds a real MCP server, but its agent takes the short way.
- The second way is a good extra task. The tools then have longer names, which begin with mcp_ml_.

## Slide 93: Security: A Server Is a Door

**Time**: ~1.5 min (THEORY)
**Talking points**:

- The door image helps: a web address is a door to the street.
- The MCP standard itself says that a person should be able to refuse a tool call.

## Slide 94: Kailash Bridge: Lesson 5.5

**Time**: ~1 min
**Talking points**:

- Compare with 5.3: the same kind of question, with tools that other agents could now share.

**Transition**: "These agents explore data. Kailash also has six that know the stages of an ML project."

---

<!-- 5.6 ML Agent Pipeline: slides 95 to 104, about 13 min -->

## Slide 95: 5.6 — ML Agent Pipeline

**Time**: ~1 min
**Talking points**:

- Today everything from Modules 1 to 4 comes back as a conversation.
- These agents give advice in text. They do not train a model, change data or start anything.

## Slide 96: The Six ML Agents

**Time**: ~1.5 min
**Talking points**:

- No new technique here. Six well-chosen Signatures for six moments in a project.
- All six methods are async, so they need await.
- Ask: "Which of these questions did you ask yourself in Module 3?"

## Slide 97: Where They Fit in a Project

**Time**: ~1 min
**Talking points**:

- Point at the bold boxes. Those are the steps where something really happens, and no agent does them.
- This is the whole Foundation course on one slide.

## Slide 98: They See Your Words, Not Your Data

**Time**: ~1.5 min
**Talking points**:

- Compare with Lesson 5.3: there the agent could look at the data with tools. Here it cannot.
- Try it live: remove the default rate from the text, and see whether the agent notices that it is missing.

## Slide 99: Choosing a Model: Say What Matters

**Time**: ~1 min
**Talking points**:

- "Probably" is the honest word. The table shows a tendency, not a promise.
- Remind them why accuracy misleads here: a model that always says "no default" is right 87% of the time.

## Slide 100: Reading Results: Check the Interpreter

**Time**: ~1.5 min (THEORY)
**Talking points**:

- 0.62 divided by 0.13 is 4.77.
- For AUC-ROC, random guessing gives 0.5. For AUC-PR it gives the share of positive cases. That is the mix-up on the slide.
- This is the main message of the lesson: use the agent on things you can check.

## Slide 101: From Drift to a Decision

**Time**: ~1.5 min
**Talking points**:

- Two agents in a chain: the second reads the first one's answer. If the first one is wrong, the second builds on it.
- PSI alone is no reason to train again. The fall in AUC-PR is.
- Exercise 5.8 produces a real drift report with DriftMonitor.

## Slide 102: Two Gates for a Person

**Time**: ~1.5 min
**Talking points**:

- First gate: before you change anything. Second gate: before the change reaches a customer.
- Write down who opened each gate, and when. Module 6 shows how to keep such records.

## Slide 103: A Checklist for Agent Advice

**Time**: ~1.5 min
**Talking points**:

- Each row is a real type of error that students know from Modules 2 and 3.
- For the first row, ask students to recall from Module 2 why a score needs rows that the model never saw.
- In the exercise, let each pair of students find one doubtful sentence in the advice they get.

## Slide 104: Kailash Bridge: Lesson 5.6

**Time**: ~1 min
**Talking points**:

- Read the table in rows: a tool that computes, and an adviser that talks about it.
- Note the similar names: FeatureEngineer is an engine that computes features. FeatureEngineerAgent only suggests them.

**Transition**: "Six agents, one after the other, and you in between. Can agents work with each other?"

---

<!-- 5.7 Multi-Agent Orchestration: slides 105 to 118, about 16 min -->

## Slide 105: 5.7 — Multi-Agent Orchestration

**Time**: ~1 min
**Talking points**:

- Orchestration means: who works when, and who gets whose result. Your code decides that.
- All agents in this exercise use the same model. They differ in their task and in what they are told.

## Slide 106: Why More Than One Agent?

**Time**: ~1 min
**Talking points**:

- Compare with a team: a team can do more, and it needs meetings.
- The last line is the most useful advice of the lesson. Many teams of agents could be one good prompt.

## Slide 107: Four Patterns at a Glance

**Time**: ~1 min
**Talking points**:

- The helper is the loop of Lesson 5.1. Its error check matters more now: without it, the next agent would work with an empty text and still sound sure.

## Slide 108: Pattern 1: Supervisor-Worker

**Time**: ~1.5 min
**Talking points**:

- `asyncio.gather` starts several async calls together and waits until all have finished.
- In the exercise your code hands out the tasks. The supervisor only joins the results. In the ready-made pattern on the next slide, the supervisor also splits the goal.
- Ask the supervisor for what is missing. That question often gives the most useful part.

## Slide 109: The Ready-Made Version

**Time**: ~1 min (THEORY)
**Talking points**:

- The workers leave their results in a shared memory. Step 3 reads them from there.
- For failed tasks the supervisor has the methods `check_failures()` and `reassign_task()`. Your code calls them.
- Ask students to say in their own words what each numbered step does.
- If experts look bored: give the supervisor a larger model than the workers, with "model" inside each config.

## Slide 110: Pattern 2: Sequential Pipeline

**Time**: ~1.5 min
**Talking points**:

- It is the children's game in which a sentence is whispered from ear to ear. Something is lost each time.
- Ask: "How would you change the code so that every stage sees the dataset facts?" Put data_context into each prompt.
- create_sequential_pipeline is the ready-made version.

## Slide 111: Errors Add Up Along a Chain

**Time**: ~1 min (THEORY)
**Talking points**:

- 0.95 to the fourth power is 0.8145.
- This is a model, not a measurement. Real stages can be better, because a later one notices an error, or worse, because errors confuse the next one.
- The same sum applies to the steps of one agent in a long ReAct run.

## Slide 112: Pattern 3: Parallel Fan-Out

**Time**: ~1.5 min
**Talking points**:

- Ask for the total with the merger: 16 seconds and $0.051.
- Never use it when one task needs the result of another.
- Pipeline.parallel in kaizen_agents.patterns.pipeline is the ready-made version.

## Slide 113: Pattern 4: Handoff

**Time**: ~1.5 min
**Talking points**:

- The four questions of the exercise go to data quality, model performance, deployment and governance.
- A silent fallback hides errors. In real use, write to the log whenever it is used.
- create_handoff_pattern does something different: it tries a task at the first level, and moves it up when that agent says it is too hard.

## Slide 114: Counting the Calls

**Time**: ~1 min (THEORY)
**Talking points**:

- Let students fill in the middle column before you show it.
- With 1,000 questions a day the handoff makes 2,000 calls. Is the router worth it?

## Slide 115: Which Pattern?

**Time**: ~1 min
**Talking points**:

- Give the class three cases: translate a report into four languages, write a summary and then check it, answer customer emails.
- Expected: parallel, sequential, handoff. Accept other answers with a good reason.

## Slide 116: Debate: Two Agents and a Judge

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Skippable. It is not in the exercise. Kaizen has create_debate_pattern.
- Link to Lesson 5.2: self-consistency votes, debate argues. Both ask the same model more than once, so both share its blind spots.
- For a loan, a person decides, whatever the judge says.

## Slide 117: A2A: Agents of Different Owners

**Time**: ~1 min (THEORY)
**Talking points**:

- One sentence to remember: MCP connects an agent to tools. A2A connects an agent to other agents.
- The exercise does not use A2A. For agents inside one program, a function call is simpler.
- Example: a travel agent of your company asks an airline's agent for a new booking. Neither sees the other's code.

## Slide 118: Kailash Bridge: Lesson 5.7

**Time**: ~1 min
**Talking points**:

- By hand first: the patterns are only loops and prompts.
- Every Delegate in the exercise has its own small budget, between $0.30 and $0.80.

**Transition**: "Everything so far runs on your laptop. The last lesson gives it a protected address."

---

<!-- 5.8 Production Deployment Capstone: slides 119 to 133, about 18.5 min -->

## Slide 119: 5.8 — Production Deployment Capstone

**Time**: ~1 min
**Talking points**:

- A web API is a set of addresses that other programs can call. Students built a first one in Exercise 4.8.
- New today: protection, an agent behind an address, and a drift check.

## Slide 120: What You Will Build

**Time**: ~1 min
**Talking points**:

- This is the map of the lesson. Come back to it when somebody is lost.
- POST sends data along, GET only asks for something.

## Slide 121: Behind the Address: The Model

**Time**: ~1 min
**Talking points**:

- Go fast. Point at the last two lines, because the endpoints use them.
- warm_cache matters: otherwise the first customer waits while the model is loaded.
- result.probabilities holds one value for each class: 0 is paid back, 1 is default.

## Slide 122: An Endpoint With a Checked Input

**Time**: ~1.5 min
**Talking points**:

- Compare with a Signature in Lesson 5.1: it also names fields, but does not check types. BaseModel, from the Pydantic library, does.
- payload.model_dump() turns the object into a dictionary.
- Do not use "from **future** import annotations" in a file with Nexus. Nexus needs the real types to read a request.

## Slide 123: Status Codes: The First Thing to Read

**Time**: ~1 min
**Talking points**:

- Ask for the code before you show the right column.
- Codes from 400 to 499 mean the caller must change something. Codes from 500 mean the server has the problem.

## Slide 124: Who Are You? Signed Tokens (JWT)

**Time**: ~1.5 min (THEORY)
**Talking points**:

- A wax seal on a letter: anyone can read the open letter, but only the owner of the ring can make the seal.
- HS256 in the settings of the exercise is the short name of this method.
- If experts look bored: with a public and a private key, the servers that check tokens cannot make them.

## Slide 125: What May You Do? Roles (RBAC)

**Time**: ~1.5 min
**Talking points**:

- Give each role as little as it needs. The outside partner needs a score, not the drift report.
- log_request_body is off, because the requests hold personal data.
- burst_size lets a caller send a few requests at once above the limit.

## Slide 126: The Way of One Request

**Time**: ~1 min
**Talking points**:

- Like an airport: each checkpoint can send you back, and only then do you reach the gate.
- Ask why the log comes first. So that refused requests are recorded too.

## Slide 127: An Agent Behind an Address

**Time**: ~1.5 min
**Talking points**:

- The rest of the function collects the text as in Lesson 5.1, and raises HTTPException(502) on an error event.
- The agent does not know how the model works inside. It explains from the inputs and the score, so its reasons are likely, not certain. Real reasons need SHAP values, from Module 3.
- The second row is important. Let students say what could go wrong.

## Slide 128: Watching for Drift

**Time**: ~1.5 min (THEORY)
**Talking points**:

- PSI is from Module 4. The number is the same as in the made-up report of Lesson 5.6, moderate.
- GET /monitor/drift returns the severity and the drifted columns, only to roles that hold read:drift.
- Drift needs many rows. You cannot see it in one request.

## Slide 129: One Function, Three Kinds of Caller

**Time**: ~1.5 min
**Talking points**:

- Endpoint or handler? Use an endpoint when you need your own address and your own permission. Use a handler for a simple function that several channels may offer.
- The handler of the exercise returns facts about the model, and no customer data.
- A handler needs at least one parameter. That is why show_inputs exists.

## Slide 130: A Session: Shared Notes

**Time**: ~1 min (THEORY)
**Talking points**:

- Compare with a cloakroom ticket: the number is useful only while the cloakroom is open.
- Ask: "Which of these notes would you be sorry to lose?" Those belong in the database.

## Slide 131: Test It Without a Server

**Time**: ~1.5 min
**Talking points**:

- Cover the right column and let students predict it. This is the best exercise of the lesson.
- To serve others you would call app.start(). It keeps running until you stop it, so register everything before that line.
- Other computers in your network can then reach it, so start it only on a network you trust.

## Slide 132: Before Real Customers Use It

**Time**: ~1 min
**Talking points**:

- The left column is a lot for one exercise. Say so.
- The last point on the right is not technical. It is the one that matters most.
- Example question: "A customer was refused and asks why. Who answers, and with what?"

## Slide 133: Kailash Bridge: Lesson 5.8

**Time**: ~1 min
**Talking points**:

- If time is short in the lab, start with Tasks 2, 3 and 7. They show the protection.

**Transition**: "Let us step back and see the whole."

---

<!-- Lab, Discussion and Synthesis: slides 134 to 146, about 14.5 min -->

## Slide 134: From Theory to Engine

**Time**: ~1 min
**Talking points**:

- A reference slide for the lab. Do not read it out.
- Ask each student to pick the row they understand least, and use the lab for it.

## Slide 135: Lab: Eight Exercises

**Time**: ~1 min
**Talking points**:

- Known data on purpose: all attention can go to the agents.
- The files are in modules/ascent05/local. The same exercises exist as notebooks and for Colab.

## Slide 136: Lab Setup

**Time**: ~1 min
**Talking points**:

- Check the .env files first. A missing key is the most common problem of the first ten minutes.
- The last box is a real rule for work, not only for this lab.

## Slide 137: Discussion: The Agent's Advice

**Time**: ~2 min
**Talking points**:

- Two minutes in pairs, then three voices in the room.
- A good answer separates two uses of the column: as an input for the model, and for checking fairness afterwards.
- Question 3 leads to Module 6: records of what an agent did, and who allowed it.

## Slide 138: Discussion: A Wrong Answer With Sources

**Time**: ~1.5 min
**Talking points**:

- Let them argue before they see the list. Cover it if you can.
- The trap in the question: "relevant" documents can still lack the one fact that matters.

## Slide 139: Discussion: Is It Worth the Money?

**Time**: ~1.5 min
**Talking points**:

- Do the sum with the class first.
- A good answer: a drift explanation is needed once a day, not 10,000 times.
- The last question is the hard one. Leave it open.

## Slide 140: What Everyone Should Remember

**Time**: ~1 min
**Talking points**:

- Ask students to choose the one line they will tell a colleague tomorrow.

## Slide 141: If You Followed the Maths

**Time**: ~1 min (THEORY)
**Talking points**:

- Skippable if time is short. Each line has its own slide with a worked example.

## Slide 142: For the Experts

**Time**: ~1 min (ADVANCED)
**Talking points**:

- The task in the box is a good project for one evening. It brings Lessons 5.1 and 5.4 together.

## Slide 143: Kailash Tools After Module 5

**Time**: ~1 min
**Talking points**:

- DataExplorer inside the tools of 5.3 and 5.5 is the example for the box.

## Slide 144: Next: Module 6

**Time**: ~1 min
**Talking points**:

- Module 6 needs two things from today: writing a Signature, and running a Delegate with tools. Finish Exercises 5.1 and 5.3 before you come.

## Slide 145: Assessment Preview

**Time**: ~1 min
**Talking points**:

- Quiz questions refer to the students' own exercise results. Tell them to keep their outputs.
- The capstone 5.8 is checked for four things: it runs, it uses Kailash engines where they fit, results are stored in the right place, and its output shows what it did.

## Slide 146: Module 5 Complete

**Time**: ~0.5 min
**Talking points**:

- Thank the class. Open the laptops and start with modules/ascent05/local/ex_1.py.

---

## Time Budget Summary

| Section                            | Slides  | Time         |
| ---------------------------------- | ------- | ------------ |
| Opening                            | 1-8     | ~11.5 min    |
| 5.1 LLM Fundamentals & Kaizen      | 9-34    | ~32.5 min    |
| 5.2 Chain-of-Thought               | 35-46   | ~14.5 min    |
| 5.3 ReAct Agents                   | 47-62   | ~20 min      |
| 5.4 RAG Systems                    | 63-83   | ~26 min      |
| 5.5 MCP Servers & Tools            | 84-94   | ~13.5 min    |
| 5.6 ML Agent Pipeline              | 95-104  | ~13 min      |
| 5.7 Multi-Agent Orchestration      | 105-118 | ~16 min      |
| 5.8 Production Deployment Capstone | 119-133 | ~18.5 min    |
| Lab, Discussion and Synthesis      | 134-146 | ~14.5 min    |
| **Total**                          |         | **~180 min** |

A break of ten minutes is not counted in this total. Best break point: after Lesson 5.3. Second choice: after Lesson 5.4.

**If time runs short, skip these first** (all are marked ADVANCED or are reference slides): "Why a Long Context Costs More", "Do New Abilities Appear Suddenly?", "Reasoning Models", "Other Agent Designs", "Joining Two Rankings Without Weights", "Beyond the Fixed Pipeline", "Debate: Two Agents and a Judge", "From Theory to Engine", "If You Followed the Maths", "For the Experts". This saves about 10 minutes.

**Do not skip**, because an exercise needs them: "Reading the Events" (all exercises), "What Is Checked, and What Is Not" (5.1), "Describing a Tool to the Model" (5.3, 5.5), "The Two Rough Scores in the Exercise" (5.4), "Two Ways to Give an Agent These Tools" (5.5), "What May You Do? Roles (RBAC)" (5.8).
