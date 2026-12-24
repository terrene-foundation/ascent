# Module 6: Alignment, Governance, RL & Production -- Speaker Notes

Total time: ~180 minutes (3 hours), plus a break of about 10 minutes

---

## Slide 1: Module 6

**Time**: ~1 min
**Talking points**:

- Read the question aloud and wait a few seconds.
- This is the last module of the Foundation Certificate. It joins what we have built so far.
- If beginners look confused: "In Module 5 we built AI that can act. Today we teach it and we limit it."
- If experts look bored: "We go through the DPO loss, the clipped PPO objective and the rules of an access decision."
  **Transition**: "Let me remind you where we have been."

---

## Slide 2: Recap: Where We Have Been

**Time**: ~1 min
**Talking points**:

- Do not teach these again. Point at one row and ask who remembers it best.
- Stress the last line: we can build, but we cannot yet change behaviour or prove control.
  **Transition**: "That gives us three questions for today."

---

## Slide 3: Three Questions for Today

**Time**: ~1 min
**Talking points**:

- Read the three questions. Each one has its own part of the day.
- If beginners look confused: "Teach it, let it practise, set limits."
- If experts look bored: "Question 2 also explains where the training method behind question 1 came from."
  **Transition**: "Why do these questions matter? Here is a real case."

---

## Slide 4: Opening Case: The Chatbot and the Refund

**Time**: ~2 min
**Talking points**:

- Tell it as a story. Pause after step 2 and ask: "Who should pay?"
- The tribunal called the airline's argument remarkable. A chatbot is part of the company's website, so the company answers for it.
- This was a small claims tribunal in one Canadian province. It does not bind courts elsewhere, but the reasoning travelled around the world.
- If experts look bored: "We do not know what technology the chatbot used. The lesson does not depend on it."
  **Transition**: "Which of today's tools would have helped?"

---

## Slide 5: What Would Have Helped?

**Time**: ~1 min
**Talking points**:

- Rows 3 and 5 are our own reading of the case, used for teaching. The decision does not discuss training or logs.
- Ask the class which row they would fix first in their own company.
- If beginners look confused: "Training is like teaching staff. A check is like a locked door. You want both."
  **Transition**: "Those are two different kinds of control. Let us name them."

---

## Slide 6: Two Kinds of Control

**Time**: ~1 min
**Talking points**:

- This is the main idea of the module. Come back to it when a student asks "why do we need governance if the model is aligned?"
- If experts look bored: "Alignment moves a probability distribution. Governance is a deterministic check outside the model."
  **Transition**: "Here is the plan for the day."

---

## Slide 7: Today's Roadmap

**Time**: ~1 min
**Talking points**:

- Teach in the morning, control in the afternoon. The break is after lesson 6.2 or in the middle of 6.3.
- Be open about the limit. All example losses in Exercises 1, 2 and 4 are made up, and the exercises say so.
- If beginners look confused: "First half: how to teach a model. Second half: how to keep it inside the rules."
  **Transition**: "We start with the simplest way to teach a model: show it good answers."

---

## Slide 8: 6.1 SFT Fine-Tuning

**Time**: ~1 min
**Talking points**:

- The model was trained on huge amounts of text by someone else. We only add the last bit.
- If beginners look confused: "A new colleague already speaks the language. You teach them how your company answers its customers."
- If experts look bored: "SFT is imitation learning: maximum likelihood on demonstrations."
  **Transition**: "But first: do you need fine-tuning at all?"

---

## Slide 9: Prompt, RAG or Fine-Tune?

**Time**: ~1 min
**Talking points**:

- Prompting and RAG come from Module 5. Many projects can stop at question 1 or 2.
- Fine-tuning is a poor way to add facts that change: you would have to train again for every change.
- If beginners look confused: "Ask better, look it up, and only then train."
  **Transition**: "Say we do need it. What does the data look like?"

---

## Slide 10: What SFT Data Looks Like

**Time**: ~2 min
**Talking points**:

- HDB is the public housing board of Singapore. Read the row aloud.
- Then show the trap. The split is by row, so the same answer lands on both sides. This is the leakage problem from Module 2. Exercise 1 prints both numbers.
- Ask: "How would you split instead?" Answer: by unique answer, so that no answer is in both parts.
- If experts look bored: "Group-aware splitting, just like splitting by patient in medical data."
  **Transition**: "That is one property of good data. Here are five more."

---

## Slide 11: Good SFT Data

**Time**: ~1 min
**Talking points**:

- Most of the work in a fine-tuning project is here, in the data.
- If beginners look confused: "The model imitates. Whatever you show it, it will do."
- If experts look bored: "LIMA's point: most knowledge comes from pre-training, and SFT mainly shapes the form of the answer."
  **Transition**: "The model does not see a table. It sees one text. How do we build it?"

---

## Slide 12: From Two Columns to One Text

**Time**: ~1 min
**Talking points**:

- A tokenizer is the part that cuts text into tokens, from Module 5. It also knows the template of its model.
- If training uses one template and your application uses another, the model gets mixed signals.
- If beginners look confused: "It is like the layout of a script for a play: name first, then what they say."
  **Transition**: "Now the model reads this text. What exactly does it learn from it?"

---

## Slide 13: What the SFT Loss Measures

**Time**: ~2 min (THEORY)
**Talking points**:

- This is the same cross-entropy idea as in classification, with every possible token as a class.
- Work out one row on the board: minus the natural log of 0.5 is 0.69.
- If beginners look confused: "Low loss means that the model was not surprised by the right answer."
- If experts look bored: "Many trainers count only the tokens of the answer. The perplexity is e to the power of this loss."
  **Transition**: "A model has billions of weights. Do we have to change all of them?"

---

## Slide 14: Full Fine-Tuning or LoRA?

**Time**: ~1 min
**Talking points**:

- Methods like LoRA are called parameter-efficient fine-tuning, or PEFT.
- The picture to keep: full fine-tuning rewrites the textbook. LoRA puts sticky notes on the pages that matter.
- If experts look bored: "Freezing helps, but an adapter can still damage general skills. Always test the old skills too."
  **Transition**: "What is on those sticky notes? Two small matrices."

---

## Slide 15: LoRA: The Core Idea

**Time**: ~2 min (THEORY)
**Talking points**:

- Say the shapes slowly. B is tall and thin, A is short and wide. Their product has the same shape as the big table.
- Rank says how many independent directions the change can have.
- If beginners look confused: "We do not touch the book. We write two short lists that together describe a small change."
- If experts look bored: "Hu et al., 2021. The gradient flows only into A and B, so optimizer state is small too."
  **Transition**: "How small is small? Let us count."

---

## Slide 16: Counting the Values That LoRA Trains

**Time**: ~2 min (THEORY)
**Talking points**:

- The two tables are examples. Do the first multiplication with the class. In Exercise 1 the students use the sizes of TinyLlama.
- The saving depends on the shape. A square table saves more than a narrow one.
- If experts look bored: "The v table is narrow because TinyLlama shares keys and values between groups of heads."
  **Transition**: "Why is such a small change enough?"

---

## Slide 17: Why Is a Small Rank Enough?

**Time**: ~1 min (THEORY)
**Talking points**:

- It is a bet, not a law. Hard tasks that are far from the base model may need a higher rank.
- If beginners look confused: "Teaching your house style is a small change for a model that already writes well."
- If experts look bored: "Module 9 measures this: you choose a rank from an error curve."
  **Transition**: "So which numbers do you choose?"

---

## Slide 18: Four LoRA Settings

**Time**: ~1 min
**Talking points**:

- These are common starting values, not rules. The data matters more than the rank.
- If you raise the rank and leave alpha alone, the factor alpha over r becomes smaller. Keep both in mind.
  **Transition**: "Even with a tiny adapter, the big frozen model must sit in memory. Can we shrink it?"

---

## Slide 19: QLoRA: Shrink the Frozen Part

**Time**: ~1 min (THEORY)
**Talking points**:

- Fewer bits means less exact numbers. For the frozen part this costs little quality, because the adapter can correct for it.
- If beginners look confused: "Store the textbook as small photos, and write the sticky notes in full quality."
- If experts look bored: "The authors call NF4 information-theoretically optimal for normally distributed weights."
  **Transition**: "How much memory does that save?"

---

## Slide 20: Memory for the Frozen Weights

**Time**: ~1 min
**Talking points**:

- Do one cell with the class: 7 billion weights times 2 bytes is 14 billion bytes, so 14 gigabytes.
- The table is arithmetic for the weights only. It is not a measurement of a training run.
- If experts look bored: "The scale numbers add a little to the 4-bit figure. With double quantisation it is about 0.13 bits per weight."
  **Transition**: "The rest of the bill depends on the training settings."

---

## Slide 21: Making Training Fit

**Time**: ~2 min
**Talking points**:

- A gradient says in which direction each trained value should move. Accumulation waits until it has heard from 16 texts.
- `gradient_checkpointing` is on by default in Kailash Align.
- If beginners look confused: "Carry the shopping in four trips instead of one. The same shopping arrives."
  **Transition**: "You now know every setting in the exercise. Here is the code."

---

## Slide 22: Kailash: Set Up SFT with LoRA

**Time**: ~2 min
**Talking points**:

- One object with the settings, one pipeline, one training call. LoRA is always on: `method="sft"` already uses the LoRA settings.
- Show the set-up live if time allows. Do not call train() in class: it stops with an error, because trl 1.0.0 no longer accepts some settings.
- When it works, train() saves the adapter, registers it and returns its name, its path and its metrics.
  **Transition**: "After training you own a new file: the adapter. How do you keep track of it?"

---

## Slide 23: The Life of an Adapter

**Time**: ~1 min
**Talking points**:

- The registry is a library catalogue, not the bookshelf. It tells you where the book should be.
- We come back to merge and export in lesson 6.4.
- If beginners look confused: "An adapter without a label is a file that nobody dares to delete."
  **Transition**: "Registering takes one call."

---

## Slide 24: Kailash: Register the Adapter

**Time**: ~1 min
**Talking points**:

- The signature describes what the adapter is and what it fits on. An adapter works only with the base model it was trained on.
- Every new version starts in staging. Nothing goes to production by accident.
- After a real run, pipeline.train() registers the adapter for you.
  **Transition**: "LoRA has relatives. One of them is worth knowing by name."

---

## Slide 25: DoRA: Split Size and Direction

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Skip this slide if time is short. The table is a good summary of the lesson.
- If beginners look confused: "Which way does the arrow point, and how long is it? DoRA learns the two answers separately."
- If experts look bored: "The scaling factor alpha over r is left out of the formula, as in the paper's main equation."
  **Transition**: "Fine-tuning can also go wrong. Here is how to notice."

---

## Slide 26: When Fine-Tuning Goes Wrong

**Time**: ~1 min
**Talking points**:

- Exercise 1 ends with an evaluation plan: three questions for the base model and the tuned model, judged by a person or a stronger model.
- Ask the class: "Which of these five would you see in a loss curve?" Only the first two.
  **Transition**: "The model can now copy good answers. Is that the same as knowing what people prefer?"

---

## Slide 27: 6.2 Preference Alignment

**Time**: ~1 min
**Talking points**:

- Judging is easier than writing. Few people can write a perfect answer, but most can say which of two is better.
- If beginners look confused: "You cannot cook like a chef, but you can tell which soup tastes better."
- If experts look bored: "Helpful, harmless, honest is the usual short form for the goal of alignment research."
  **Transition**: "What does such a comparison look like in our data?"

---

## Slide 28: A Preference Pair

**Time**: ~1 min
**Talking points**:

- Read the two answers aloud and ask which one the class prefers, and why.
- Then ask what else differs between them. Wait for "it is longer". This is a real property of our practice data.
- The other 480 rows are copies. After a random split, the same pairs are on both sides. Good enough to practise the set-up, too narrow for a real project.
- Exercise 2 prints both weak points: the copies and the length.
  **Transition**: "Where do such pairs come from?"

---

## Slide 29: Collecting Preference Pairs

**Time**: ~1 min
**Talking points**:

- The last box is the most important one for managers. "Aligned" always means aligned with somebody.
- If experts look bored: "A model can also do the comparing. Then you inherit the model's biases; we meet them later in this lesson."
  **Transition**: "Now a little maths. How do you turn "A is better than B" into a number?"

---

## Slide 30: Bradley-Terry: From Scores to Choices

**Time**: ~2 min (THEORY)
**Talking points**:

- This is the Bradley-Terry model from 1952. You know the sigmoid from logistic regression in Module 3.
- Read the table row by row before the formula.
- If beginners look confused: "Two chess players with the same rating each win half of the games. The larger the gap, the more often the stronger one wins."
- If experts look bored: "It is logistic regression on the score difference."
  **Transition**: "The first famous method used these scores directly. It is called RLHF."

---

## Slide 31: RLHF: The Long Way

**Time**: ~1 min
**Talking points**:

- PPO is a reinforcement learning method. We explain it in the next lesson; for now it means "practise for a score".
- The study result shows why alignment matters: a model 100 times smaller was preferred, on the prompts used there.
- If beginners look confused: "First copy, then get a judge, then practise in front of the judge."
  **Transition**: "What exactly does step 4 try to achieve?"

---

## Slide 32: The Goal: More Reward, but Stay Close

**Time**: ~1 min (THEORY)
**Talking points**:

- Left part: average score over questions x and answers y. Right part: the brake.
- If beginners look confused: "Improve, but stay recognisable."
- If experts look bored: "This KL-regularised objective has a known best solution. DPO starts from exactly that fact."
  **Transition**: "Two extra models and a practice loop. Is there a shorter way?"

---

## Slide 33: DPO: The Short Way

**Time**: ~1 min
**Talking points**:

- The insight: the scores are only needed to compare two answers. So compare the two answers directly.
- If beginners look confused: "Instead of hiring a judge and practising in front of them, learn straight from the past verdicts."
- If experts look bored: "The policy itself plays the role of the reward model."
  **Transition**: "Here is that loss."

---

## Slide 34: The DPO Loss

**Time**: ~2 min (THEORY)
**Talking points**:

- Do not read the formula from left to right. Start inside, with step 1, and work outwards.
- The probability of an answer is the product of the probabilities of its tokens, so its log is a sum.
- If beginners look confused: go straight to the green box. That is the whole idea.
  **Transition**: "Let us put numbers in."

---

## Slide 35: The DPO Loss by Hand

**Time**: ~2 min (THEORY)
**Talking points**:

- Compute the second row on the board: 2 minus minus 1 is 3, times 0.1 is 0.3, sigmoid is 0.57, minus log is 0.55.
- Useful check for real runs: if a DPO loss does not start near 0.69, something is wrong with the set-up.
- If experts look bored: "Exercise 9.2 checks the gradient of this loss."
  **Transition**: "For those who want to know where the formula comes from, here is the short version."

---

## Slide 36: Where the DPO Loss Comes From

**Time**: ~2 min (ADVANCED)
**Talking points**:

- Skip for a beginner class. The next slides do not need it.
- If experts look bored: this slide is for them. Ask why Z depends on x only.
- Common question: "Is the trained model really the best one?" Only if the model is flexible enough and the pairs cover enough. In practice it is an approximation.
  **Transition**: "One number in the formula is yours to choose."

---

## Slide 37: Choosing Beta

**Time**: ~1 min
**Talking points**:

- Students often get the direction wrong. Repeat it: higher beta, closer to the start.
- Connect to the pairs we saw: with a low beta and "longer is better" pairs, the model would write longer and longer.
- If experts look bored: "At the same gap, a larger beta saturates the sigmoid sooner, so the gradient dies earlier and the model stops moving."
  **Transition**: "When is DPO the right choice?"

---

## Slide 38: DPO or RLHF?

**Time**: ~1 min
**Talking points**:

- Ask the class to choose for a task in their own company. First question: which data do you have?
- If beginners look confused: "Take the simple method first. Move on only if it is not good enough."
  **Transition**: "DPO has relatives for other kinds of data."

---

## Slide 39: The Wider Family

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Do not teach each row. The table answers one question: "What if my data does not look like pairs?"
- GRPO was used for DeepSeek's mathematics and reasoning models, where an answer can be checked by a program.
- Skip if time is short.
  **Transition**: "Back to the exercise. It sets up a second adapter, with QLoRA. How do the two compare?"

---

## Slide 40: DPO and QLoRA Answer Different Questions

**Time**: ~2 min
**Talking points**:

- QLoRA here means SFT with 4-bit frozen weights. DPO could use 4-bit weights as well.
- Ask: "So how do we find the better model?" Lead them to: give both the same questions and judge the answers.
- If beginners look confused: "One is about the lesson, the other is about the size of the school bag."
  **Transition**: "Judging answers by hand is slow. Can a model do it?"

---

## Slide 41: LLM-as-Judge

**Time**: ~2 min
**Talking points**:

- In a well-known study (Zheng et al., 2023) strong judges agreed with people in over 80% of cases, about as often as people agreed with each other. That was for general chat questions. Test it for yours.
- Write the criteria down. "Which is better?" alone gives you the judge's taste.
- Exercise 2 shows this pattern but does not call a model, so you need no API key.
  **Transition**: "A judge has habits of its own."

---

## Slide 42: Three Habits of an LLM Judge

**Time**: ~2 min (THEORY)
**Talking points**:

- The honest result here is 1 to 1. Counting every answer would say 4 wins of 8 for the new model, and hide that the judge followed the position twice.
- If experts look bored: "Exercise 9.2 tests a judge against preference labels."
  **Transition**: "A judge is one tool. Here are the others."

---

## Slide 43: Other Ways to Measure a Language Model

**Time**: ~1 min
**Talking points**:

- Perplexity is e to the power of the average loss per token. You saw that loss in lesson 6.1.
- Ask for an example where word overlap fails. "You may sell after five years" against "Selling is possible once 60 months have passed".
  **Transition**: "Now the code for this lesson."

---

## Slide 44: Kailash: Set Up DPO

**Time**: ~1 min
**Talking points**:

- Compare with the SFT set-up: another method name, a DPOConfig instead of an SFTConfig, and a second data set.
- The learning rate is smaller than for SFT, because we adjust a model that already works.
- `method="sft_then_dpo"` runs both stages one after the other.
  **Transition**: "And the two other pieces: 4-bit weights and evaluation."

---

## Slide 45: Kailash: QLoRA and the Evaluator

**Time**: ~1 min
**Talking points**:

- `use_qlora` is one switch. It turns on NF4 and double quantisation. It does not turn on the paged optimizer.
- `compare` runs the same benchmark tasks on both adapters and returns the difference for each task. For your own questions there is `evaluate_custom`, with a scoring function that you write.
- This is a good place for the break.
  **Transition**: "We used the word "reward" many times. Now we meet the field where it comes from."

---

## Slide 46: 6.3 RL Fundamentals

**Time**: ~1 min
**Talking points**:

- RL fits when decisions follow one another and each one changes the situation for the next: stock, traffic lights, games, robots.
- If beginners look confused: "Learning to ride a bicycle. Nobody can give you the answer sheet."
- If experts look bored: "The data distribution depends on the policy, so it moves while you learn."
  **Transition**: "The exercise uses a small shop. Let us look at the loop."

---

## Slide 47: The RL Loop: A Shop That Orders Stock

**Time**: ~1 min
**Talking points**:

- Trace one turn of the loop with your finger: action, then reward and new state, then the next action.
- Ask: "Why could an order look bad today?" Because the cost is paid at once, and the sales come on later days.
  **Transition**: "Let us name every part, with the numbers of the exercise."

---

## Slide 48: The Words of RL, in the Shop

**Time**: ~2 min
**Talking points**:

- Give the class one minute to find these words in their own work. A call centre: state is the queue, action is how many people to assign.
- The word policy here means a decision rule. In lesson 6.5 a policy is something else: a written rule of the organisation.
  **Transition**: "How is the reward computed? Let us do one day by hand."

---

## Slide 49: One Day in the Shop

**Time**: ~2 min
**Talking points**:

- Work it out on the board before you show the last row.
- Then ask: "Is ordering 50 really that bad?" Today's reward does not tell you. The stock that is left has a value too.
- This is why RL needs the idea of value, which comes in a few slides.
  **Transition**: "Mathematicians have a name for such a problem."

---

## Slide 50: Markov Decision Process (MDP)

**Time**: ~1 min (THEORY)
**Talking points**:

- In our shop we know S, A and R. The agent does not know P: it learns from samples.
- If beginners look confused: "In chess, the board tells you everything. You need not know the earlier moves."
- If experts look bored: "Ask what is missing in our state. The step number: near day 30 it is wise to stop ordering, and the agent cannot see the end coming."
  **Transition**: "How do we say that one situation is better than another?"

---

## Slide 51: Policy, Value and Q-Value

**Time**: ~2 min (THEORY)
**Talking points**:

- Read both formulas in words: the average of all future rewards, where later rewards count a little less.
- If beginners look confused: "V rates your position on the board. Q rates one move."
  **Transition**: "The gamma in these formulas is a number you choose."

---

## Slide 52: The Discount Factor

**Time**: ~1 min (THEORY)
**Talking points**:

- Gamma is patience. Choose it from the task: how many steps pass between a decision and its effect?
- In the shop, stock is sold within a few days, so even 0.9 would see its worth.
  **Transition**: "Now the most famous idea in RL. It turns a long sum into one step."

---

## Slide 53: The Bellman Expectation Equation

**Time**: ~2 min (THEORY)
**Talking points**:

- Do the three steps on the board. Step 3 needs the Markov property: tomorrow's state is enough.
- If beginners look confused: stay with the green sentence. It is all they need.
- If experts look bored: "For a fixed policy this is one linear equation per state. You can solve it exactly."
  **Transition**: "Let us solve a tiny one."

---

## Slide 54: Bellman by Hand: A Shop with Two States

**Time**: ~2 min (THEORY)
**Talking points**:

- Let the class try the two equations for a minute before you show the right side.
- 771 is not one day's profit. It is the discounted sum over a shop that runs for ever.
- If experts look bored: "With thousands of states you iterate instead: guess all values, apply the equation, repeat until nothing changes."
  **Transition**: "So far the policy was given. What if we always take the best action?"

---

## Slide 55: The Bellman Optimality Equation

**Time**: ~1 min (THEORY)
**Talking points**:

- One word changes: average becomes maximum.
- Two families of methods follow. Some learn Q and take the best action, like DQN. Others learn the policy directly, like PPO, which we use.
  **Transition**: "To learn from samples, the agent must try things. How much?"

---

## Slide 56: Explore or Exploit?

**Time**: ~1 min
**Talking points**:

- Exploring is one reason why RL usually trains in a simulation. Bad tries cost nothing there.
- If experts look bored: "DQN explores with an epsilon-greedy rule: with a small probability, take a random action."
  **Transition**: "How does the agent change its policy after a try?"

---

## Slide 57: Policy Gradient: Do More of What Worked

**Time**: ~2 min (THEORY)
**Talking points**:

- Start with the plain sentence: do more of what worked better than expected.
- If beginners look confused: "A tip of 5 is great in a cafe and poor in a grand hotel. It depends on what is usual."
- If experts look bored: "Subtracting V leaves the gradient unbiased and lowers its variance."
  **Transition**: "There is a danger: one lucky day can change the policy far too much. PPO prevents that."

---

## Slide 58: PPO: Take Small Steps

**Time**: ~2 min (THEORY)
**Talking points**:

- The min always takes the more careful of the two values.
- The setting in the exercise is called `clip_range`.
- If beginners look confused: "Change your golf swing a little, play a round, then change it again."
- If experts look bored: "The clip is not a hard limit on the policy. It removes the reason to go further, in each update."
  **Transition**: "Numbers make this clear."

---

## Slide 59: The Clip by Hand

**Time**: ~2 min (THEORY)
**Talking points**:

- Do rows 2 and 4 with the class. For row 4 ask: "Which is smaller, minus 2.8 or minus 2.4?"
- If experts look bored: "In the flat parts the gradient is zero, so that sample stops pushing."
  **Transition**: "One piece is open: how do we estimate the advantage?"

---

## Slide 60: GAE: Estimating the Advantage

**Time**: ~1 min (THEORY)
**Talking points**:

- This is the bias-variance trade-off from Module 3 in a new place.
- The setting in the exercise is `gae_lambda`.
- If beginners look confused: "Judge a decision after one day, or after a month? A bit of both."
  **Transition**: "Now we can put the whole training loop together."

---

## Slide 61: The PPO Loop and Its Settings

**Time**: ~1 min
**Talking points**:

- Match each setting to its step. That is the whole configuration of Exercise 3.
- PPO throws data away because the old days came from an old policy. This is called on-policy learning.
- If experts look bored: "Stable-Baselines3 finishes the round it has started, so it really plays 25 times 2,048 steps, which is 51,200."
  **Transition**: "PPO is not the only method."

---

## Slide 62: Other RL Methods

**Time**: ~1 min (ADVANCED)
**Talking points**:

- Skip if time is short. The exercise uses PPO only.
- Our shop has 51 actions, so DQN would work too. For a keen student: change the algorithm, replace the settings made for PPO (n_steps, n_epochs, gae_lambda, clip_range) by settings of DQN, and load the result with DQN.load.
  **Transition**: "The hardest part of RL is not the method. It is the reward."

---

## Slide 63: Reward Design and Reward Hacking

**Time**: ~2 min
**Talking points**:

- Tell the boat story and let people laugh. Then ask where this happens with people: sales targets, waiting time targets.
- Answers for the shop: without storage cost it has no reason to keep the stock low. Without the penalty it cares less about empty shelves, though it still loses the sale.
- If experts look bored: "Goodhart's law: a measure that becomes a target stops being a good measure. Module 9 builds a simulation of this."
  **Transition**: "So test the reward before you train."

---

## Slide 64: Test the Reward Before You Train

**Time**: ~1 min
**Talking points**:

- Two minutes of checking can save an hour of training.
- In Python, the star underscore collects the return values that we do not need.
  **Transition**: "Suppose the agent is trained and earns something. Is that good?"

---

## Slide 65: Beat a Simple Rule First

**Time**: ~2 min
**Talking points**:

- Example: with 15 in stock, the rule orders 45. With 25 in stock, it orders nothing.
- The two numbers come from the test part of the exercise. They are the same on every computer, because the seed is fixed.
- If beginners look confused: "Before you buy a robot, check whether a kitchen timer does the job."
  **Transition**: "To compare fairly, everyone must play the same days."

---

## Slide 66: A Fair Comparison

**Time**: ~1 min
**Talking points**:

- Ask the class what else could make a comparison unfair.
- The division by the square root is the standard error from Module 2.
  **Transition**: "Now to the code. First the environment."

---

## Slide 67: Kailash: Describe the World

**Time**: ~2 min
**Talking points**:

- Gymnasium is the common standard for RL environments. Any environment with reset and step can be trained.
- The dots stand for code that you find in the exercise.
- If beginners look confused: "Reset sets up the board. Step makes one move and tells you what happened."
  **Transition**: "Then one object trains the agent."

---

## Slide 68: Kailash: Train with RLTrainer

**Time**: ~1 min
**Talking points**:

- Point at each setting and ask what it does. All of them were on the PPO loop slide.
- This training runs in class: a normal CPU is enough. SWITCH TO LIVE CODING here.
- The rl extra is needed: pip install "kailash-ml[rl]".
  **Transition**: "With several environments and agents, you want an overview."

---

## Slide 69: Kailash: Registries for Worlds and Policies

**Time**: ~1 min
**Talking points**:

- Exercise 3 registers the environment with Gymnasium directly and does not need these registries. In a team they answer "which agent was trained on what, and how good was it?"
- `my_shop:InventoryEnv` means: the class InventoryEnv in the file my_shop.py.
  **Transition**: "Remember the PPO box in the RLHF picture? Now it makes sense."

---

## Slide 70: RL Meets Alignment

**Time**: ~1 min (THEORY)
**Talking points**:

- This closes the circle between lessons 6.2 and 6.3. Let students find the third column themselves, if time allows.
- If experts look bored: "And the KL term from lesson 6.2 does a job similar to the clip: do not run away from what works."
  **Transition**: "Back to our adapters. We have two of them. How do we ship one model?"

---

## Slide 71: 6.4 Model Merging & Evaluation

**Time**: ~1 min
**Talking points**:

- Students mix these two up all the time. Write both on the board and point back to them during the lesson.
- If beginners look confused: "Writing your notes into the book, or combining the notes of two people."
  **Transition**: "First: one adapter into its base model."

---

## Slide 72: Merge One Adapter into Its Base Model

**Time**: ~1 min (THEORY)
**Talking points**:

- Merging does not train anything. It is one multiplication and one addition for each adapted table.
- Always keep the base model and the adapter. The merged file is a product that you can build again.
- If experts look bored: "Merging into 4-bit weights rounds the result. So merge into the 16-bit base, then quantise."
  **Transition**: "When should you merge, and when not?"

---

## Slide 73: Keep the Adapter Separate, or Merge?

**Time**: ~2 min
**Talking points**:

- GGUF is a file format for running language models on ordinary computers. Ollama is a program that runs such files.
- Let the class decide for two cases: a phone app without internet (merge), a service with one style for each of 40 customers (separate).
  **Transition**: "Now the second meaning: combining two adapters."

---

## Slide 74: Linear Merge: The Weighted Average

**Time**: ~1 min (THEORY)
**Talking points**:

- It works well when the two adapters are similar, for example two versions of the same training.
- Averaging several full models of the same start is also called a model soup (Wortsman et al., 2022).
- If beginners look confused: "Mix two recipes half and half. Twice the sugar in one and no sugar in the other gives you neither cake."
  **Transition**: "TIES settles the disagreement before it averages."

---

## Slide 75: TIES: Trim, Elect Sign, Merge

**Time**: ~1 min (THEORY)
**Talking points**:

- Do the first row together: plus total 0.40, minus total 0.30, so plus wins, and only 0.40 is left to average.
- In the last row a trimmed value is 0. It has no sign, so it does not count in the average: 0.60 divided by 2.
- Common mistake: counting heads. Two minus values do not beat one large plus.
  **Transition**: "DARE takes another way: it throws dice."

---

## Slide 76: DARE: Drop and Rescale

**Time**: ~1 min (THEORY)
**Talking points**:

- You know this trick: dropout, one of the LoRA settings in lesson 6.1, also drops at random and rescales.
- DARE prepares each adapter. Afterwards you still average, or use TIES.
- Exercise 4 explains TIES and DARE in text. For two kinds of training in one adapter, the practical way is: train SFT first, then DPO on top.
  **Transition**: "The merged model is large. Can we make it smaller for daily use?"

---

## Slide 77: Quantisation for Deployment

**Time**: ~1 min
**Talking points**:

- GGUF, from the last table, is a file format that can hold weights at many of these sizes.
- The sizes are arithmetic: weights times bits, divided by 8.
- If beginners look confused: "A photo saved with fewer colours. Smaller, and usually still clear."
  **Transition**: "Each of these steps can damage the model. So we test after each one."

---

## Slide 78: Evaluate After Every Step

**Time**: ~1 min
**Talking points**:

- Use the same questions and the same settings for all four versions. Turn random choice of words off, so that differences come from the model.
- If version 3 differs clearly from version 2, look for a mistake: wrong base model or wrong adapter.
  **Transition**: "Who decides which version is live? The registry."

---

## Slide 79: Stages: From Staging to Production

**Time**: ~1 min
**Talking points**:

- The stages have the same names as for models in ModelRegistry, in Module 3.
- `promote` changes a label. It does not train, copy or test anything.
- A second label, merge_status, runs beside it: separate, merged, exported.
  **Transition**: "The code for merging is one call."

---

## Slide 80: Kailash: Merge and Export

**Time**: ~1 min
**Talking points**:

- Exercise 4 registers two adapters, shows these calls as text and promotes one adapter. There are no trained weights, so nothing is merged.
- The full road: train, register, evaluate, promote, merge, export, deploy.
- A merged language model goes to Ollama or vLLM. ModelRegistry and InferenceServer are for tabular models, like the credit model in the capstone.
  **Transition**: "That completes the first half: we can teach a model. Now: who controls what it does?"

---

## Slide 81: 6.5 AI Governance with PACT

**Time**: ~1 min
**Talking points**:

- Remember the two kinds of control from the start. The first half changed what a model tends to do. Now we limit what it can do.
- If beginners look confused: "Your office badge. It does not make you a good person. It decides which doors open."
- If experts look bored: "We separate three things: who you are, what you may do, and what was recorded."
  **Transition**: "Why do companies care? Partly because the law does."

---

## Slide 82: The EU AI Act: Four Levels of Risk

**Time**: ~2 min
**Talking points**:

- The Act can also apply to a company outside the EU, if its system is used there.
- Makers of general-purpose AI models, such as large language models, have a separate set of duties. That is a layer for models, not a fifth level.
- If beginners look confused: "The law sorts uses by how much harm they can do, like traffic rules for bicycles and for lorries."
- If experts look bored: "Credit scoring of people is in Annex III. Fraud detection is excepted there."
  **Transition**: "It is a law with dates, and they moved this year."

---

## Slide 83: The EU AI Act: Dates and Duties

**Time**: ~2 min
**Talking points**:

- Older material gives August 2026 and August 2027 for high-risk systems. An amendment, in force since 27 July 2026, moved them to December 2027 and August 2028.
- Dates can move again. Check the official time line of the Commission before you teach this slide or plan by it.
- We know of no fine under the Act so far. Do not claim one.
- If experts look bored: "Module 10 turns some of these duties into code."
  **Transition**: "What about Singapore?"

---

## Slide 84: Singapore: Voluntary Tools, One Law, One Regulator

**Time**: ~1 min
**Talking points**:

- Singapore has no single general AI law like the EU's.
- MAS guidelines are expectations of the regulator, not a law. For a bank, that difference is small in practice.
- PDPA is the Personal Data Protection Act. MAS is the Monetary Authority of Singapore.
- If the class works in Singapore, ask who has used AI Verify, or who works under MAS.
  **Transition**: "How does a program help with such rules, and where does it stop?"

---

## Slide 85: What PACT Can Do, and What People Must Do

**Time**: ~1 min
**Talking points**:

- Be careful with big promises here. PACT supports compliance work; it does not replace it.
- Ask: "Which cell in the last column is hardest in your organisation?"
  **Transition**: "The first row speaks of addresses. That is the grammar of PACT."

---

## Slide 86: D, T, R: The Grammar of Accountability

**Time**: ~2 min
**Talking points**:

- Read the example from left to right, one piece at a time. Then ask who is the boss of this role: remove the last piece, D1-R1-T1-R1.
- The address shows a position, not a name. If the person changes, the address stays.
- If beginners look confused: "Like a postal address: country, city, street. Here: department, team, role."
  **Transition**: "Here is a real one from the exercise."

---

## Slide 87: The Organisation of Exercise 5

**Time**: ~1 min
**Talking points**:

- Let the class find the address of the compliance officer and of the person above.
- T1 stands on its own because the file does not place the MLOps team under a department head.
- Three teams in the file have no head. PACT adds an empty, vacant head role for each, so the compiled list has more entries than the file.
- If experts look bored: "A vacant head gets only a narrow interim envelope, and after 24 hours its actions and those below it are blocked, unless you name a stand-in."
  **Transition**: "How do you write such an organisation down?"

---

## Slide 88: Write the Organisation in YAML

**Time**: ~1 min
**Talking points**:

- This is a shortened part of the file in Exercise 5. The exercise has three departments, four teams and seven roles.
- Indentation counts, as in Python. Most errors are a space too many or a wrong id.
  **Transition**: "Now the program reads the file and gives out the addresses."

---

## Slide 89: Kailash: Compile the Organisation

**Time**: ~1 min
**Talking points**:

- Never type addresses by hand in real code. Look them up by role id, as the dictionary does: addresses can change when the organisation changes.
- `Address` is the class for one address. It can check the grammar and name the roles above.
  **Transition**: "We know who everybody is. What may they do?"

---

## Slide 90: The Operating Envelope: Five Dimensions

**Time**: ~2 min
**Talking points**:

- Learn the five names in this order. The whole Foundation uses exactly these words.
- The money limit is for each single action. A total for the day is a different matter, and we come to it in lesson 6.7.
- If beginners look confused: "The job description of the agent, but one that a computer can check."
  **Transition**: "The envelope says what a role may do. A second system says what it may read."

---

## Slide 91: Clearance: Five Levels of Secrecy

**Time**: ~1 min
**Talking points**:

- The examples in the second column are ours. Every organisation has to classify its own data.
- The compliance officer has a lower clearance than the engineer. That is fine: need decides, not rank.
  **Transition**: "Envelope and clearance are easy to mix up."

---

## Slide 92: Two Checks: What You Do, What You Read

**Time**: ~1 min
**Talking points**:

- If a verdict surprises you, first ask which of the two checks you called.
- Your code must call the right check. The engine does not guess that an action also reads data.
  **Transition**: "verify_action has four possible answers."

---

## Slide 93: Four Verdicts

**Time**: ~2 min
**Talking points**:

- Four instead of two answers, because the world has more than yes and no. Held is the place where people come in.
- Ask for examples of held from daily work: a payment above a limit that needs a second signature.
- If experts look bored: "If the engine itself fails with an error, the verdict is blocked. That is called fail-closed, and it comes in the next lesson."
  **Transition**: "Here it is in code."

---

## Slide 94: Kailash: The GovernanceEngine

**Time**: ~2 min
**Talking points**:

- One engine for one organisation. It holds the roles, the clearances and the envelopes.
- The clearance in the YAML file is only a wish. grant_clearance makes it real. The exercise loops over all seven roles.
- Read the reason aloud. A good reason saves hours of searching.
  **Transition**: "And this is how a role gets its envelope."

---

## Slide 95: Kailash: Set an Envelope

**Time**: ~1 min
**Talking points**:

- Read the inner part first: the list of allowed actions. Everything around it says for whom and by whom.
- Stop at the red box. Setting the envelope belongs to creating the role, not to a later clean-up.
- Give every role an envelope before it acts.
  **Transition**: "The agent itself never gets the engine. It gets a copy of its rights."

---

## Slide 96: A Snapshot, Not the Engine

**Time**: ~1 min
**Talking points**:

- This is task 5 of Exercise 5. The error is the desired result.
- If beginners look confused: "You get a printout of your access rights, not the password of the access system."
- If experts look bored: "It is a frozen dataclass. The design question is who holds the engine, not how strong the snapshot is."
  **Transition**: "The check works when we call it. In the next lesson, the agent cannot act without it."

---

## Slide 97: 6.6 Governed Agents

**Time**: ~1 min
**Talking points**:

- An agent from Module 5 is a language model plus tools. The tools are the dangerous part, so the check belongs in front of them.
- If beginners look confused: "The new colleague may ask the storekeeper for any machine. The storekeeper looks at the list."
- If experts look bored: "This is the classic reference monitor: small, outside the model, and on every path to the tools."
  **Transition**: "First, how do limits pass from one role to the next?"

---

## Slide 98: Monotonic Tightening: Limits Only Get Stricter

**Time**: ~2 min (THEORY)
**Talking points**:

- Monotonic means: it moves in one direction only. Here: tighter.
- If beginners look confused: "A manager with a limit of 1,000 cannot give a colleague a limit of 5,000."
- If experts look bored: "It makes the review easy: to know the most an agent can do, it is enough to read the envelopes above it."
  **Transition**: "Sometimes one task needs even less than the role allows."

---

## Slide 99: Role Envelope and Task Envelope

**Time**: ~1 min (THEORY)
**Talking points**:

- The sign in the formula is the intersection: only what is in both lists.
- Good practice: an agent with a wide role gets a small task envelope for each job. If something goes wrong, the damage is small.
- The exercises use role envelopes only.
  **Transition**: "What happens if something in the check itself breaks?"

---

## Slide 100: Fail-Closed: If in Doubt, No

**Time**: ~1 min
**Talking points**:

- Ask the class for a door that must fail open, and one that must fail closed. Hospitals give good examples of both.
- Repeat the last box: give every role an envelope before it acts.
  **Transition**: "Now follow one tool call through the code."

---

## Slide 101: What execute_tool Does

**Time**: ~2 min
**Talking points**:

- The order is the point: check first, act second. When an error is raised, nothing has happened yet.
- Two locks, one behind the other: the tool must be registered, and the action must be in the envelope.
- If beginners look confused: "First the guest list, then the ticket check, then the party."
  **Transition**: "And in Exercise 6 it looks like this."

---

## Slide 102: Kailash: PactGovernedAgent

**Time**: ~2 min
**Talking points**:

- Common mistake: `_tool_fn=export_data()` with brackets. Then Python runs the tool first, and the check comes too late.
- PactGovernedAgent contains no language model. It is the guard, not the agent.
- `resource` is a label here. Whether a role may read a piece of data is a separate check: check_access.
- SWITCH TO LIVE CODING if time allows.
  **Transition**: "How does a real agent from Module 5 get behind this guard?"

---

## Slide 103: Put an Agent's Tools Behind the Guard

**Time**: ~1 min
**Talking points**:

- Returning a clear text lets the agent explain the refusal to the user, instead of crashing.
- The import of the two error classes comes from pact, as on the slide before.
- If experts look bored: "Ask yourself which paths avoid the wrapper: a shell tool, a second database connection, a library that phones home."
  **Transition**: "How do you prove that the guard works?"

---

## Slide 104: Prove It: The Tool Must Not Have Run

**Time**: ~1 min
**Talking points**:

- Exercise 6 has exactly this pattern: practice tools that write their name into a list when they really run.
- Ask: "What would the list show if we had written the brackets by mistake?" The name would be there, before the error.
  **Transition**: "We can stop an action. Can we also show, months later, what was decided?"

---

## Slide 105: Audit Chains: A Record That Shows Changes

**Time**: ~2 min (THEORY)
**Talking points**:

- Read the record like a sentence: at this time, this role asked for this action; it was blocked, for this reason.
- The chain does not prevent a change. But a change to the details of an earlier record becomes visible.
- The engine records its decisions, not the inputs and outputs of your model. If you need those, your code must log them.
- If beginners look confused: "Every page ends with a code made from its text and from the code of the page before. Change the text, and the codes no longer agree."
  **Transition**: "One guarded agent is easy. What about a whole team of them?"

---

## Slide 106: 6.7 Agent Governance at Scale

**Time**: ~1 min
**Talking points**:

- Ask who has worked in a company that grew fast. The same three problems appear with people.
- If beginners look confused: "One guard dog is easy. Fifty need a plan."
  **Transition**: "The exercise has a small team of agents."

---

## Slide 107: The Team of Exercise 7

**Time**: ~1 min
**Talking points**:

- Compare the three workers: small, different sets of actions. That is a design decision, not an accident.
- The supervisor may do five actions, the sum of the workers' actions. By monotonic tightening the workers cannot have more.
- Three teams in the YAML file have no head and appear as vacant roles in the output. Ignore them.
  **Transition**: "Let us test the limits of the whole team."

---

## Slide 108: Tool Restrictions Across the Team

**Time**: ~1 min
**Talking points**:

- Exercise 7 checks these actions with verify_action. Let students predict the table before they run the code.
- The check happens for each role on its own. The supervisor does not act through the worker.
  **Transition**: "Actions are clear. Now the data. Clearance alone does not decide."

---

## Slide 109: Clearance and Trust Posture: The Lower One Counts

**Time**: ~2 min (THEORY)
**Talking points**:

- In check_access the posture does one thing: it sets the ceiling. The approving and watching must be built into your process.
- Two independent dials. The clearance says how far we trust the role with data. The posture says how closely someone is watching right now.
- A new agent starts under supervision and earns more freedom. That is a decision by people, and it should be recorded.
- If beginners look confused: "A surgeon in training has the right to operate, but only while the teacher is in the room."
  **Transition**: "Even that is not enough. There is a second question."

---

## Slide 110: Three Questions of check_access

**Time**: ~2 min (THEORY)
**Talking points**:

- Go through the example with the class: which of the three questions says no, even to the owner of the data? It is the first one: SUPERVISED stops at CONFIDENTIAL.
- "Same branch" means: the owner's own branch, or a role above the owner.
- If experts look bored: "Default deny again. No rule that allows means no."
  **Transition**: "Here are the results for three kinds of data."

---

## Slide 111: Who May Read What? The Results of Exercise 7

**Time**: ~2 min
**Talking points**:

- Cover the table and let the class predict each cell with the three questions.
- With the posture DELEGATING, the supervisor and the model worker can read the credit applications. The data quality worker still cannot.
- Leave the risk officer open. The exercise prints the result, with a reason.
  **Transition**: "Sometimes another department should read your data. That needs a rule."

---

## Slide 112: Share on Purpose, Not by Accident

**Time**: ~1 min
**Talking points**:

- The policy is written, has an owner and can expire. An e-mail with an attachment has none of these.
- The exercise does not create a policy. Good students can add this one and run check_access again.
- If beginners look confused: "You may not get into the archive by asking a colleague with a key to carry the box out for you."
  **Transition**: "Two of the three problems are solved. The third one is money."

---

## Slide 113: Budgets for a Team

**Time**: ~2 min
**Talking points**:

- 100 actions of 1 dollar each pass an envelope of 5 dollars and still cost 100 dollars. That is why you need both.
- The right-hand table is a design that you program. PACT tells you whom to ask; sending the message is your code.
- BudgetTracker comes with the package kaizen-agents. The exercise does not use it.
  **Transition**: "Everything is checked. Now everything must be written down."

---

## Slide 114: One Audit Trail for the Whole Team

**Time**: ~1 min
**Talking points**:

- The right-hand column is what auditors ask about. Decide early what else your code should log.
- Without a store the engine writes nothing. The integrity check then has nothing to check, so it is happy.
- You cannot add yesterday's records tomorrow. Switch the store on before the system goes live.
  **Transition**: "All of it together is one loop."

---

## Slide 115: Kailash: One Engine, Many Agents

**Time**: ~1 min
**Talking points**:

- One engine for all agents, so there is one set of rules and one audit trail. The engine can be used from several threads at once.
- Compare the output with the table of tool restrictions from before.
  **Transition**: "You have all the parts. Time to build the full platform."

---

## Slide 116: 6.8 Foundation Capstone: The Full Platform

**Time**: ~1 min
**Talking points**:

- Follow the request with your finger. Each box is something the class has already built: Module 3, Module 4 and this module.
- If beginners look confused: "Reception, security, expert, answer. And a visitor book."
  **Transition**: "The exercise builds this in five steps."

---

## Slide 117: The Capstone in Five Steps

**Time**: ~1 min
**Talking points**:

- The exercise does not start the web server. It calls the function directly, so that it can run in any notebook.
- If experts look bored: "Ask what is missing for production. We come to that list in three slides."
  **Transition**: "The heart of it is one short function."

---

## Slide 118: Check First, Then Act

**Time**: ~2 min
**Talking points**:

- The features come from a helper on this slide, to keep it short. The exercise writes them out.
- Ask: "What if the function made a payment instead of a prediction?" Then the wrong order would be a disaster, not only wasted work.
- `flagged` would also count as allowed in PACT. This function is stricter on purpose: only `auto_approved` passes.
  **Transition**: "Nexus then offers the function to callers."

---

## Slide 119: Nexus: One Function, Several Callers

**Time**: ~1 min
**Talking points**:

- Exercise 8 names the same two ways: API and command line. Nexus 2.0.1 does not offer the function over MCP, although its log prints "MCP Tool". For agents, use the MCPServer from Module 5.
- Do not start the server in a notebook: the cell would never finish.
  **Transition**: "The capstone uses three packages. Where are the others?"

---

## Slide 120: What Each Package Does in a Full Platform

**Time**: ~1 min
**Talking points**:

- Eight packages, each with one job. You have used all of them by now.
- Ask each table group to choose one next step and say what it would add for the bank.
  **Transition**: "Is the system ready for real customers?"

---

## Slide 121: Ready for Production? A Checklist

**Time**: ~1 min
**Talking points**:

- Go through the list for a system in the students' own companies. Most will find two or three gaps.
- Module 10 goes further: privacy, attacks, compliance rules and several organisations.
  **Transition**: "Now it is your turn. Here is the lab."

---

## Slide 122: Lab: Eight Exercises

**Time**: ~1 min
**Talking points**:

- The last column helps students to check themselves. Ask them to explain each result, not only to reach it.
- Scaffolding is low, because this is the last Foundation module. Point to the hints in the files.
  **Transition**: "A few words on the set-up."

---

## Slide 123: Lab Set-Up

**Time**: ~1 min
**Talking points**:

- Exercise 3 trains for real. Start it first if your computer is slow, and read on while it runs.
- Never write a path or a key into the code. The loader and the .env file do that.
  **Transition**: "Before the lab, let us discuss some cases."

---

## Slide 124: Discussion: Teaching a Model

**Time**: ~3 min
**Talking points**:

- Give each group one case and two minutes. Then one minute for each answer.
- Case 1: for SFT take the transcripts with five stars as good answers. For DPO you need two answers to the same question; stars on different calls are not pairs. KTO could use good and bad single answers.
- Case 2: data with only long answers, or too narrow. Settings: learning rate, number of epochs, rank, and beta if DPO was used.
- Case 3: same episodes for both? How large is the spread? Is the simulation like the real shop? Start in shadow: the agent proposes, the rule still decides.
  **Transition**: "And now the control side."

---

## Slide 125: Discussion: Who Is in Control?

**Time**: ~3 min
**Talking points**:

- Case 1: training may be allowed, because it changes nothing for customers. Going into production should be held, and a named person decides. The address of the agent tells you who.
- Case 2: clearance follows need, not rank. A good answer names whom to ask for access.
- Case 3: you can show every checked action, and every refusal. A change to the details of an earlier record becomes visible. You cannot show anything that avoided the check. Honest answers win trust here.
  **Transition**: "Let us collect what to remember."

---

## Slide 126: What Everyone Should Remember

**Time**: ~1 min
**Talking points**:

- Let students say the five points before you show them.
- These five need no formula. Every manager in the room should be able to repeat them.
  **Transition**: "For those who followed the maths, a few more."

---

## Slide 127: If You Followed the Maths

**Time**: ~1 min (THEORY)
**Talking points**:

- Ask an expert to explain the last box to the class in one minute.
- Module 9 derives these ideas step by step and builds them by hand.
  **Transition**: "You have now met the whole Kailash platform."

---

## Slide 128: Your Kailash Map After Module 6

**Time**: ~1 min
**Talking points**:

- Let this sink in. In Module 1, many in this room had never written a line of Python.
- Ask everyone to name one engine that they would use at work next week.
  **Transition**: "What comes after the Foundation Certificate?"

---

## Slide 129: Next: Module 7, Deep Learning

**Time**: ~1 min
**Talking points**:

- Modules 7 to 10 lead to the Advanced Certificate. They expect the Foundation Certificate.
- Module 9 takes lessons 6.1 to 6.4 further, Module 10 takes lessons 6.5 to 6.8 further.
  **Transition**: "One last thing: how your work is assessed."

---

## Slide 130: Assessment and the Foundation Certificate

**Time**: ~1 min
**Talking points**:

- Students who did the exercises themselves are well prepared.
- For persistence and observability, ask: "Where will somebody else find your results next month?"
  **Transition**: "Open your laptops."

---

## Slide 131: Module 6 Complete

**Time**: ~1 min
**Talking points**:

- Thank the class. For many of them the way was long.
- Repeat the first step: "Open Exercise 1 in the folder of Module 6."
- Stay for questions. Many will ask about the certificate and about Module 7.

---

## Time Budget Summary

| Section                        | Slides  | Time         |
| ------------------------------ | ------- | ------------ |
| Opening and recap              | 1-7     | ~8 min       |
| 6.1 SFT Fine-Tuning            | 8-26    | ~25 min      |
| 6.2 Preference Alignment       | 27-45   | ~26 min      |
| 6.3 RL Fundamentals            | 46-70   | ~36 min      |
| 6.4 Model Merging & Evaluation | 71-80   | ~11 min      |
| 6.5 AI Governance with PACT    | 81-96   | ~22 min      |
| 6.6 Governed Agents            | 97-105  | ~13 min      |
| 6.7 Agent Governance at Scale  | 106-115 | ~14 min      |
| 6.8 Foundation Capstone        | 116-121 | ~7 min       |
| Lab, discussion and synthesis  | 122-131 | ~14 min      |
| **Total**                      |         | **~176 min** |

**Breakdown by marker**: FOUNDATIONS: ~123 min | THEORY: ~48 min | ADVANCED: ~5 min

**If you run short of time**, skip the ADVANCED slides first: 25, 36, 39, 62 (~5 min). No exercise needs them, except for the word DoRA in lesson 6.1.

**Best break point**: after slide 45 (Kailash: QLoRA and the Evaluator), between alignment and reinforcement learning.

**Live coding opportunities**: slide 22 (Kailash: Set Up SFT with LoRA), set-up only; slide 68 (Kailash: Train with RLTrainer), a real training run on a CPU; slide 94 (Kailash: The GovernanceEngine); slide 102 (Kailash: PactGovernedAgent).

**Check before class**: the dates on slide 83 (The EU AI Act: Dates and Duties) and the documents on slide 84 (Singapore: Voluntary Tools, One Law, One Regulator). They show the position on 24 December 2026.
