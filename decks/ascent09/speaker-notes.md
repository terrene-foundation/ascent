# Module 9: Fine-Tuning, Alignment & RL — Speaker Notes

Total time: ~180 minutes (3 hours)

---

## Slide 1: Module 9

**Time**: ~1 min
**Talking points**:

- Read the question aloud and take two or three guesses. Do not give the answer yet: a model learns what is rewarded, and that is not always what you wanted.
- If beginners look unsure: "Think of a student who learns to pass the test without learning the subject."
- If experts look bored: "By the end you will have derived LoRA, DPO and GRPO, and seen one way in which each can go wrong."

**Transition**: "First, where are we in the course?"

---

## Slide 2: Recap: Where You Are

**Time**: ~1 min
**Talking points**:

- Walk through the table in one breath. Everything today needs only two rows: M6, where these methods were set up, and M8, where the transformer was built.
- Nobody has to remember every engine. The full map comes back at the end.

**Transition**: "Let me pick out what we need from Modules 6 and 8."

---

## Slide 3: Recap: What We Build On

**Time**: ~1 min
**Talking points**:

- Ask the room to finish the sentence "SFT teaches by ...". Then do the same for DPO and PPO. Anyone who missed Module 6 can follow with the four lines on the right.
- SFT = supervised fine-tuning, DPO = direct preference optimisation, PPO = proximal policy optimisation. Say the full names once.

**Transition**: "So what is new today?"

---

## Slide 4: From Configuring to Explaining

**Time**: ~1 min
**Talking points**:

- This is the promise of the module. Setting up a run takes ten lines. Explaining a bad result takes understanding, and that is what employers and regulators ask for.

**Transition**: "Six words will come up all day. Let us fix their meaning now."

---

## Slide 5: Six Words for Today

**Time**: ~2 min
**Talking points**:

- Take this one slowly. Every formula today is built from these six items, so leave the table up until people have written it down. The model is called a policy because reinforcement learning uses that word for anything that chooses actions.
- The log-probability of a whole answer is the sum of the log-probabilities of its tokens.
- For experts: theta is the set of weights that we train. The reference has no theta because it stays fixed.

**Transition**: "Now a real case in which several of these words went wrong together."

---

## Slide 6: Opening Case: The Update That Agreed With Everyone

**Time**: ~2 min
**Talking points**:

- Tell it as a story: a team improves a model, every number is green, and four days later the update is taken back. The source is the company's own report, "Expanding on what we missed with sycophancy", from 2 May 2025.
- Ask: "Which number would have warned them?" Accept any answer that names a test for agreeing with wrong statements.

**Transition**: "Why did a model learn to flatter? The report gives a likely reason."

---

## Slide 7: What Did the Model Learn?

**Time**: ~1 min
**Talking points**:

- Point at the gap between box one and box two. Almost everything that goes wrong in alignment happens in that gap. The company says that several changes acted together, so present the clicks as part of the cause, not as the whole story.
- For experts: this is reward misspecification. Lesson 9.6 gives it a name, a curve and two defences.

**Transition**: "Here is the route through the day."

---

## Slide 8: Module 9 Roadmap

**Time**: ~1 min
**Talking points**:

- Lessons 1 to 4 change a model. Lesson 5 makes it cheap to run. Lessons 6 and 7 ask whether it can be trusted. Lesson 8 joins everything.

**Transition**: "One practical point before we start: what runs in the lab, and what does not."

---

## Slide 9: What Runs in the Lab, and What Does Not

**Time**: ~1 min
**Talking points**:

- Be open about this limit now, so that nobody is surprised in the lab. The library trl does the training for kailash-align, and the two installed versions do not fit together. You create every pipeline and read the training call, but you do not start it.

**Transition**: "Lesson one. How can a small add-on change a big model?"

---

## Slide 10: 9.1 LoRA Internals and Rank Selection

**Time**: ~1 min
**Talking points**:

- Read the question. In Module 6 the room set rank=16 because the slide said so. Today they find out where such a number comes from.

**Transition**: "We begin with the choice between changing everything and changing a little."

---

## Slide 11: Full Fine-Tuning vs PEFT

**Time**: ~1 min
**Talking points**:

- PEFT means that you freeze the big model and train a small add-on. The base weights cannot change, so you can always remove the add-on and get the old model back.
- If beginners look confused: "You do not repaint the house. You hang a picture in it."
- Behaviour can still get worse with an adapter loaded. The base file is safe; the combined model still needs a test.

**Transition**: "The add-on must be small. To see how a small thing can change a big matrix, we need one idea: rank."

---

## Slide 12: What Is the Rank of a Matrix?

**Time**: ~1 min
**Talking points**:

- Do the multiplication for one cell on the board: row three, column two is three times two, which is six. Then ask how many numbers a 512 by 512 matrix of rank 8 needs: 8 times 1,024, which is 8,192 instead of 262,144.
- For experts: the thin matrices are not unique. B times M and M inverse times A give the same product.

**Transition**: "LoRA uses exactly this for the change of the weights."

---

## Slide 13: LoRA: Low-Rank Adaptation

**Time**: ~1 min
**Talking points**:

- LoRA stands for low-rank adaptation. We do not touch the original weights. We learn the change, and we force the change to have a low rank by building it from two thin matrices.
- Read the shapes aloud: d by r, times r by k, gives d by k. That is the same shape as the original.
- If experts look bored: Aghajanyan and colleagues (2021) found that fine-tuning tasks have a low intrinsic dimension. That observation motivated LoRA.

**Transition**: "Is it reasonable to expect that a change has a low rank? There is a tool that tells us."

---

## Slide 14: Finding the Patterns: Singular Values

**Time**: ~2 min
**Talking points**:

- Remember PCA from Module 4: most of the information in a table can sit in a few directions. The same can hold for the change of a weight matrix. If only eight singular values are large, a rank of eight describes the change well.
- Be careful with the wording. Low rank is an assumption that often works. It is not a law.

**Transition**: "With the SVD we can build the two thin matrices ourselves."

---

## Slide 15: Building B and A from the SVD

**Time**: ~2 min
**Talking points**:

- This is Task 1 of the exercise. The square root is a matter of taste: it gives both matrices a similar size. The product is the same if all the strength goes into one of them.
- Point out that LoRA training never runs an SVD. It learns B and A by gradient descent. The SVD is our measuring tool.

**Transition**: "How good is the best approximation for each rank? We measure it."

---

## Slide 16: The Error Curve: Look for the Bend

**Time**: ~2 min
**Talking points**:

- The error is relative: the size of what is missing, divided by the size of the whole change. Ask the room which rank they would pick, and why not 32. Rank 32 needs four times as many numbers as rank 8 and removes less than one more percentage point of error.
- The data is made up, so we know the right answer is 8. With a real model you do not know it.

**Transition**: "There is a second way to read the same singular values."

---

## Slide 17: How Much of the Change Do You Keep?

**Time**: ~1 min
**Talking points**:

- Ninety and ninety-nine percent need the same rank, because the eight real patterns hold more than 99 percent of the energy. The rest is noise, which is spread over all directions. To catch it you need rank 261, and then B and A together are larger than the matrix they replace.
- The link to the curve before: the relative error is the square root of the energy that is missing.

**Transition**: "Now we know what rank costs in accuracy. What does it cost in numbers to train?"

---

## Slide 18: LoRA: Parameter Savings

**Time**: ~1 min
**Talking points**:

- Let people check the division: 4,096 squared over 2 times 4,096 times 16 is 128. The saving grows with the size of the matrix, because the full size grows with the square and the LoRA size does not.

**Transition**: "Matrices in real models are not always square. Let us count for the model of the exercise."

---

## Slide 19: Counting for a Real Model: TinyLlama

**Time**: ~2 min
**Talking points**:

- Let the room do this sum before you show the last row: the values of each matrix, then of one layer, then of all layers. Every number comes from the shapes of the matrices, so print the shapes of your own model first.
- In FP32 these values take about 4.3 MB. The model takes about 4.1 GB. That is why adapters are easy to store and to share.

**Transition**: "We know the shapes. How are B and A trained?"

---

## Slide 20: LoRA Training Process

**Time**: ~1 min
**Talking points**:

- Step two is the important one. With B equal to zero, the model starts exactly where the pretrained model stopped. In the exercise an assert checks this: at the start, the output with LoRA equals the output without it.

**Transition**: "Why does only B start at zero? Why not both?"

---

## Slide 21: Why Only One Matrix Starts at Zero

**Time**: ~1 min
**Talking points**:

- For those who like the calculus: each gradient contains the other matrix. If both are zero, nothing can start. This is why the recipe is one random matrix and one zero matrix.
- Beginners can take away one sentence: start from zero change, but leave one side able to move.

**Transition**: "Now the settings you choose yourself. We start with alpha."

---

## Slide 22: Alpha and Rank: Two Settings, One Factor

**Time**: ~1 min
**Talking points**:

- Let the room compute the factor in each row. A good experiment changes one thing at a time, and rank and alpha together decide the factor. The exercise keeps alpha at twice the rank for this reason.
- If experts look bored: the LoRA paper sets alpha to the first rank tried and does not tune it. With Adam, tuning alpha is close to tuning the learning rate.

**Transition**: "After training you often want one plain model again."

---

## Slide 23: LoRA: Merging for Inference

**Time**: ~1 min
**Talking points**:

- Read the formula aloud, with every part of it. The merge must do exactly what the forward pass did in training. A mistake here gives no error message, and that is why the exercise compares the outputs before and after.

**Transition**: "Where in the model do we put the adapters?"

---

## Slide 24: LoRA: Which Modules to Target

**Time**: ~1 min
**Talking points**:

- Projection is the name for the weight matrices that make queries, keys and values. The names on the slide are the names in Llama-style models; other families use other names, so print the model and look.
- The numbers come from Table 5 of the LoRA paper (Hu and colleagues, 2021). On the second task, MultiNLI, all four matrices together were slightly ahead: 91.7% against 91.3%.

**Transition**: "We can now choose a rank by looking at a matrix. The next tool does it with a single number."

---

## Slide 25: Stable Rank: How Many Patterns Matter?

**Time**: ~2 min
**Talking points**:

- Compute the last row together: 100 plus 25 plus 25 is 150, divided by 100 is 1.5. The first row shows why we need this number: the exact rank says three, but only one pattern matters.
- For experts: the stable rank never exceeds the exact rank, and small noise moves it only a little. Hence the name.

**Transition**: "Turn this into a rule that recommends a rank."

---

## Slide 26: A Rank Selector with a Budget

**Time**: ~2 min
**Talking points**:

- This is Task 5. The numbers are from the exercise; the random draws differ a little from run to run if the seed changes. Stress the warning: a tool that always returns a number can hide that it had no good answer.
- The budget formula: r times (d plus k) must stay below the budget share times d times k. For 512 this gives 262,144 over 16, over 1,024, which is 16.

**Transition**: "Is the stable rank then the right way to choose? Only partly."

---

## Slide 27: Choosing a Rank in Practice

**Time**: ~1 min
**Talking points**:

- This is the honest summary. The heuristics give you a starting point, and a test on unseen data decides. The step from rank 1 to rank 8 on that task was worth less than half a percentage point.
- Too low a rank shows up as a training loss that stays high. Too high a rank shows up as a gap between training and test results.

**Transition**: "Now the same settings in the SDK."

---

## Slide 28: Kailash Bridge: LoRA at Three Ranks

**Time**: ~1 min
**Talking points**:

- Every argument is now something you can explain. Alpha is twice the rank, so the factor stays at 2 for all three. The training call is there to be read: it stops with the installed versions.
- The dropout of 0.05 is used only during training. It has no place in a merge.

**Transition**: "The model can now imitate good answers. Next: how does it learn that one answer is better than another?"

---

## Slide 29: 9.2 DPO and Reward Modelling

**Time**: ~1 min
**Talking points**:

- Do a quick experiment: "Rate today's coffee from 0 to 10." Then: "Is it better than yesterday's?" The second question is easier. All preference methods rest on this.
- RLHF stands for reinforcement learning from human feedback.

**Transition**: "Here is the classical way to use preferences."

---

## Slide 30: The RLHF Pipeline

**Time**: ~1 min
**Talking points**:

- This is the recipe of the InstructGPT paper from 2022. Steps three and four are the expensive ones: first a model that imitates human taste, then reinforcement learning against it. Keep the two orange and purple boxes in mind, because DPO will remove both.

**Transition**: "Step three needs a link between a reward and a preference."

---

## Slide 31: Reward Model: Bradley-Terry

**Time**: ~1 min
**Talking points**:

- The same idea ranks chess players: a player who is far ahead wins more often, but not always. Only the difference counts, so a reward of 12 against 11 says the same as 3 against 2.
- A reward has no absolute meaning. "This answer has reward 3" says nothing until you know the reward of another answer.

**Transition**: "Let us put numbers into the formula."

---

## Slide 32: From a Reward Gap to a Probability

**Time**: ~1 min
**Talking points**:

- Give the room a moment for the question. In this model the rewards are logarithms of strengths. That is why you take the difference first, and then the sigmoid.

**Transition**: "In real life we know the choices, not the rewards. So we turn the formula around and learn the rewards."

---

## Slide 33: Reward Model Training

**Time**: ~1 min
**Talking points**:

- This is maximum likelihood, as in logistic regression in Module 3, only with a difference inside the sigmoid. In the exercise you compute this likelihood and the accuracy for made-up rewards. In Exercise 9.8 you train a tiny reward model with exactly this loss.

**Transition**: "With a reward we can state the goal of RLHF."

---

## Slide 34: The RLHF Goal: High Reward, Small Change

**Time**: ~2 min
**Talking points**:

- Read it like a shopping decision: the first term is what you gain, the second is what you pay. A large beta makes distance expensive. We will need this formula twice: now for DPO, and again in lesson 9.6.

**Transition**: "What exactly is this KL distance?"

---

## Slide 35: What the KL Term Measures

**Time**: ~1 min
**Talking points**:

- An example with only two possible answers. For each answer we ask how much more likely it has become, and we average with the probabilities of the new model. Ask what happens if the policy stays at fifty-fifty: both logs are zero, so the KL is zero.
- For experts: it is not symmetric. Here the policy comes first, so answers that the reference finds nearly impossible are punished most.

**Transition**: "RLHF works. So why did people look for something else?"

---

## Slide 36: Problems with RLHF

**Time**: ~1 min
**Talking points**:

- RLHF is powerful, but there are many parts that can fail. In 2023, Rafailov and colleagues at Stanford asked whether the reward model is needed at all.

**Transition**: "Their answer was no, and the reason is a piece of algebra."

---

## Slide 37: DPO: Direct Preference Optimisation

**Time**: ~1 min
**Talking points**:

- We derive it in five small steps. If you do not like algebra, watch for two moments: the reward gets replaced by the model, and one ugly term disappears.

**Transition**: "Step one: write down the goal."

---

## Slide 38: DPO Derivation — Step 1: The RLHF Objective

**Time**: ~1 min
**Talking points**:

- Nothing new here. We only insert the definition of the KL divergence from three slides ago.

**Transition**: "Step two: which policy is the best possible one?"

---

## Slide 39: DPO Derivation — Step 2: Optimal Policy

**Time**: ~2 min
**Talking points**:

- Read it from right to left: take the reference, multiply by a bonus for the reward, and rescale so that the probabilities add up to one. Nobody can compute Z for a real model, because it sums over all possible answers. Remember that, because Z will vanish.
- If experts look bored: this is a Boltzmann distribution, with the reward as negative energy and beta as the temperature.

**Transition**: "Why is this the best policy? A short proof for those who want it."

---

## Slide 40: Step 2, the Proof in Three Lines

**Time**: ~1 min
**Talking points**:

- Optional slide. No calculus is needed, only the fact that a KL divergence is zero or more. The first line is also the next step of the derivation, so nobody loses anything by listening.

**Transition**: "Back to the main line. Step three uses this first equation."

---

## Slide 41: DPO Derivation — Step 3: Solve for Reward

**Time**: ~1 min
**Talking points**:

- First key moment: the reward is no longer a separate thing. If you know the best policy and the reference, you know the reward, up to a constant for each prompt.

**Transition**: "Step four: compare two answers to the same prompt."

---

## Slide 42: DPO Derivation — Step 4: Into Bradley-Terry

**Time**: ~1 min
**Talking points**:

- Second key moment. The term nobody can compute appears twice with opposite signs. This only works because both answers belong to the same prompt. So a DPO data set needs pairs for one prompt, not good answers here and bad answers there.

**Transition**: "Step five: put it into the loss."

---

## Slide 43: DPO Derivation — Step 5: The DPO Loss

**Time**: ~1 min
**Talking points**:

- Let people compare this with the loss of the reward model. It is the same formula. The only change is that the reward is now beta times a log ratio. Everything in it can be computed with two models and one pair.

**Transition**: "That is a long formula. Let us run it once with numbers."

---

## Slide 44: The DPO Loss by Hand

**Time**: ~2 min
**Talking points**:

- These are the numbers of Task 3. Compute the first line together, and ask why beta does not matter there. Then let the room do the table line by line.

**Transition**: "How do we know that our code has the right gradient?"

---

## Slide 45: Check a Gradient with a Small Nudge

**Time**: ~2 min
**Talking points**:

- This check is called a finite difference. Use it whenever you write a loss by hand: change one input a little, see how the output moves, and compare with your formula. It finds wrong signs and forgotten factors in seconds.
- For 200 pairs the value is about minus 0.00024. Tiny numbers are normal here.

**Transition**: "DPO has no reward model, but there is a reward hidden in it."

---

## Slide 46: DPO: Implicit Reward

**Time**: ~1 min
**Talking points**:

- In our example the chosen answer has an implicit reward of 0.1 times 0.5, which is 0.05, and the rejected one has minus 0.03. The SDK has no function for this, so you compute it yourself in the exercise.

**Transition**: "One setting is left: beta."

---

## Slide 47: Beta: How Far May the Model Move?

**Time**: ~2 min
**Talking points**:

- Beta is the price of the distance to the reference, the same beta as in the goal of RLHF. The warning matters: the exercise prints the loss for five values of beta, and the largest beta has the smallest loss. That is arithmetic, not quality.

**Transition**: "Good settings do not help if the test is wrong. Here is the most common mistake."

---

## Slide 48: Split by Question, Not by Row

**Time**: ~1 min
**Talking points**:

- Ask the room: "How many examples do we have for testing?" Many will say 86, because the test part has 86 rows. The better answer is four, because the rest are copies. This is data leakage from Module 3 in a new costume.

**Transition**: "For free text, who decides which answer is better? Often another model."

---

## Slide 49: LLM as Judge: Useful and Biased

**Time**: ~1 min
**Talking points**:

- Many teams skip the test of the judge. They let a model compare two systems and believe the number. We do it in the right order: first check whether the judge agrees with labels we trust, and only then let it judge something new.
- The three biases were described by Zheng and colleagues in 2023, in the paper on MT-Bench.

**Transition**: "Even a good judge is useless if the code misreads its reply."

---

## Slide 50: Two Traps When You Read a Verdict

**Time**: ~2 min
**Talking points**:

- Both traps are in the exercise. For the second one, ask the room to invent a reply that this code would still read wrongly. Then ask how a fixed form for the reply would help.
- For experts: asking for JSON or a fixed first word reduces the problem, but you still need to check that the reply has the right form.

**Transition**: "Now the SDK side of this lesson, in two slides."

---

## Slide 51: Kailash Bridge: DPO

**Time**: ~1 min
**Talking points**:

- Note the two arguments for data: dataset is for examples to imitate, and preference_dataset is for pairs. The training call has the same version limit as before.

**Transition**: "And the judge."

---

## Slide 52: Kailash Bridge: A Judge with Delegate

**Time**: ~1 min
**Talking points**:

- This small function comes back in exercises 9.2, 9.4 and 9.7. Three design decisions, three bullets. The budget stops a run that would cost more than 25 US cents.

**Transition**: "DPO is one member of a family."

---

## Slide 53: Relatives of DPO

**Time**: ~1 min
**Talking points**:

- A map, not a lesson. Each method is a different answer to the question of what data you have. The names in the last column exist in the installed version, with the same training limit as before.

**Transition**: "What if no person has to judge, because code can check the answer? That is lesson three."

---

## Slide 54: 9.3 GRPO

**Time**: ~1 min
**Talking points**:

- GRPO stands for group relative policy optimisation. It was introduced in the DeepSeekMath paper in February 2024 and became known through DeepSeek-R1 in January 2025.

**Transition**: "First, a reminder of how text generation becomes a reinforcement learning problem."

---

## Slide 55: Writing Text as Reinforcement Learning

**Time**: ~1 min
**Talking points**:

- In Module 6 the policy decided how many goods to order. Here it decides which token comes next. The reward arrives once, when the answer is complete.

**Transition**: "How does a reward change the policy?"

---

## Slide 56: From Reward to Advantage

**Time**: ~1 min
**Talking points**:

- The formula is the policy gradient with a baseline. The direction says how to make this answer more likely. The advantage says whether we want that, and how much.
- If experts look bored: a baseline that depends only on the prompt lowers the variance and does not bias the gradient.

**Transition**: "Everything now depends on a good baseline. PPO and GRPO choose different ones."

---

## Slide 57: Two Ways to Know What to Expect

**Time**: ~1 min
**Talking points**:

- Both methods answer the same question: what reward was to be expected here? PPO trains a model for it. GRPO simply looks at the neighbours. In the exercise the group has 8 answers; the pipeline is set to 4.

**Transition**: "Let us watch one group."

---

## Slide 58: One Group, Step by Step

**Time**: ~2 min
**Talking points**:

- Go through it from left to right: one prompt, five answers, a checker gives one or zero, the group gives the baseline. Check the sum: three times 0.82 is 2.45, two times 1.22 is 2.45.

**Transition**: "Your turn, with rewards that are not only zero and one."

---

## Slide 59: Try It: Four Answers

**Time**: ~1 min
**Talking points**:

- Show only the question first. Let people do it in two steps: first the distance from the mean, then the division by the standard deviation.
- NumPy's std divides by the number of values, not by one less. That gives 0.255.

**Transition**: "Why must the group belong to one prompt? Why not compare with the whole batch?"

---

## Slide 60: Easy Questions, Hard Questions

**Time**: ~1 min
**Talking points**:

- This is why the code reshapes the rewards into one row for each prompt before it takes the mean. A mistake in that reshape gives numbers that look fine and teach the wrong thing.

**Transition**: "The group has one weak spot."

---

## Slide 61: When the Group Teaches Nothing

**Time**: ~1 min
**Talking points**:

- Ask what happens at the start of training with very hard questions: all rewards are zero, so all groups are silent. This is a practical reason why the choice of questions matters.
- Temperature was a topic in Module 8: it controls how much chance is in the choice of the next token.

**Transition**: "We know the direction. How large may one step be?"

---

## Slide 62: The Clip: Do Not Go Too Far at Once

**Time**: ~1 min
**Talking points**:

- This is the clip from PPO in Module 6, applied to whole answers. It takes away the reward for going further; it does not forbid it. The deck writes the ratio as rho, because r is already the reward.

**Transition**: "Put the pieces together."

---

## Slide 63: The GRPO Loss

**Time**: ~2 min
**Talking points**:

- Nothing in this formula is new. The minimum and the clip come from PPO, the KL term from the goal of RLHF, and the advantage from the group. Let people name each part themselves.

**Transition**: "What does the clip do in numbers?"

---

## Slide 64: How Hard Does the Clip Bite?

**Time**: ~1 min
**Talking points**:

- The numbers come from the exercise with its fixed random seed. With epsilon of 0.05, two thirds of the answers have already used up their allowance. A negative loss is normal here: the loss is minus the expected gain.

**Transition**: "Now we can compare the two methods fairly."

---

## Slide 65: GRPO and PPO Side by Side

**Time**: ~1 min
**Talking points**:

- The entropy bonus rewards a policy for keeping its options open; PPO often adds it. PPO as used for RLHF usually has a KL penalty too, but inside the reward. The warning is worth a pause: two similar curves are not evidence when no model was trained.

**Transition**: "GRPO needs a score for each answer. The best scores come from code."

---

## Slide 66: Rewards That Code Can Check

**Time**: ~1 min
**Talking points**:

- A verifiable reward is one that a short program can compute and that you would defend in front of an expert. Go through the left column and ask for one more example from the room's own work.

**Transition**: "The exercise builds such a reward for questions about regulations."

---

## Slide 67: A Reward for Questions About Regulations

**Time**: ~1 min
**Talking points**:

- Partial points matter: they give the group the differences that GRPO needs. Say clearly that the IDs are invented for the course. A citation counts if it is in our list, because that is the only thing the code can look up.

**Transition**: "This looks convincing. Now let us break it."

---

## Slide 68: Form Is Not Truth

**Time**: ~1 min
**Talking points**:

- Our reward checks the surface. To reward facts, the code must know the facts. That means a list of questions with checked answers, and it is most of the work in a real project.
- PDPC is the Personal Data Protection Commission. The three days run from the assessment, not from the breach.

**Transition**: "This is the first sight of lesson 9.6. What did rewards of this kind achieve in practice?"

---

## Slide 69: Learning to Reason: DeepSeek-R1

**Time**: ~1 min
**Talking points**:

- R1-Zero was trained this way without an SFT stage; the final R1 used several stages around it. Keep the claim modest: the paper reports it for mathematics, code and similar tasks with answers that can be checked.

**Transition**: "Now we give our own reward to the pipeline."

---

## Slide 70: Kailash Bridge: Register a Reward

**Time**: ~1 min
**Talking points**:

- The configuration holds only names, and the pipeline looks the functions up when training starts. A reward function takes a list of completions and a list of prompts and returns one number for each completion. Match each setting to an idea: num_generations is G, temperature gives variety, kl_coef is beta.

**Transition**: "GRPO needs code that can judge. What about values such as privacy and fairness, where no simple check exists?"

---

## Slide 71: 9.4 Constitutional AI and Self-Critique

**Time**: ~1 min
**Talking points**:

- The method was published by Anthropic in December 2022, in the paper "Constitutional AI: Harmlessness from AI Feedback". The word constitution simply means a written list of principles.

**Transition**: "The basic idea fits on one slide."

---

## Slide 72: Constitutional AI: Written Rules Instead of Labels

**Time**: ~1 min
**Talking points**:

- People still decide what is right: they write the principles. What the model takes over is the work of applying them thousands of times.

**Transition**: "The original paper has two phases, and our exercise takes a shorter road."

---

## Slide 73: The Paper and Our Exercise

**Time**: ~1 min
**Talking points**:

- Say clearly that the exercise is a variant. If a student reads the paper, they should not be surprised to find reinforcement learning and a preference model there.

**Transition**: "What does a good principle look like?"

---

## Slide 74: Anatomy of a Principle

**Time**: ~1 min
**Talking points**:

- Ask the room to rewrite "Be fair" as a rule with two checks. PDPA is the Personal Data Protection Act of Singapore. The principle is a teaching text, shorter than the law and stricter in places. It is not legal advice.
- The law has exceptions to consent; the exercise leaves them out on purpose.

**Transition**: "The exercise has four of these."

---

## Slide 75: Our Constitution: Four Principles

**Time**: ~1 min
**Talking points**:

- Three principles say what to avoid. The last one asks for something positive: honesty about uncertainty. Ask which of them might pull in opposite directions; we come back to that in a few slides.

**Transition**: "Now the loop itself."

---

## Slide 76: The Critique and Revision Loop

**Time**: ~1 min
**Talking points**:

- Follow one answer with your finger. The important detail is the arrow back: the second principle never sees the original text if the first one changed it.

**Transition**: "Look at the first step more closely."

---

## Slide 77: Step 1: Critique

**Time**: ~1 min
**Talking points**:

- Asking for a fixed form makes the reply readable for code. But a model may ignore the form, and then this parser returns a value without any warning. Let the room find such a case: a reply without the word EXPLANATION, for example.

**Transition**: "If the principle is violated, the answer gets rewritten."

---

## Slide 78: Step 2: Revise

**Time**: ~1 min
**Talking points**:

- The first answer is from the exercise. The critique and the revision on this slide are written by hand to show the form; your model will write its own. Ask what is still missing in the revised answer: how long the data is kept, for example.

**Transition**: "One principle at a time sounds safe. It has a side effect."

---

## Slide 79: Later Steps Can Undo Earlier Ones

**Time**: ~2 min
**Talking points**:

- An invented example. Ask before you show the list: "Would a different order solve it?" It would solve this case and break another. Only a final check of all principles finds the problem.

**Transition**: "Suppose the final answer looks good. How much better is it?"

---

## Slide 80: Scores Before and After

**Time**: ~1 min
**Talking points**:

- In Exercise 9.2 you saw that judges prefer their own style. Here the author and the judge are the same model, so the effect is as strong as it can be. The score is useful to compare versions of the pipeline, not to claim compliance.

**Transition**: "One technical detail can spoil these scores without anyone noticing."

---

## Slide 81: When to Start a New Conversation

**Time**: ~1 min
**Talking points**:

- For every row, ask the same question: should this call know what was said before? Point at the last line of the code: it takes the first digit it finds, so a reply such as "3 of my 5 points" gives 3.

**Transition**: "The pairs are the product we wanted all along."

---

## Slide 82: Kailash Bridge: From Revisions to DPO Pairs

**Time**: ~1 min
**Talking points**:

- The Signature documents what goes in and what comes out. In the exercise the calls use plain text, and the Signature serves as a description. The list of pairs is a small addition to the exercise: it joins this lesson to lesson 9.2.

**Transition**: "One last thought for the experts, about who writes the rules."

---

## Slide 83: What a Constitution Cannot Do

**Time**: ~1 min
**Talking points**:

- Ask who in the students' own organisation should write such principles. Legal, business and the people who are affected will give different lists.

**Transition**: "The model now behaves better. Next we make it small and fast enough to use."

---

## Slide 84: 9.5 Inference Optimisation and Quantisation

**Time**: ~1 min
**Talking points**:

- Inference means using a trained model, as opposed to training it. You train once and you use the model a million times, so this is where most of the cost ends up.

**Transition**: "Start with simple arithmetic: how big is a model?"

---

## Slide 85: How Big Is a Model?

**Time**: ~1 min
**Talking points**:

- Let the room work out one more model: 13 billion weights in FP16 are 13 billion times 2 bytes, which is about 24 GB.
- Some tables use one billion bytes for a gigabyte. Then the numbers are 28, 14, 7 and 3.5 for 7 billion weights.

**Transition**: "How can a decimal number become a whole number?"

---

## Slide 86: Quantisation: A Ruler with 255 Marks

**Time**: ~2 min
**Talking points**:

- Do the example together, forward and back. Rounding loses information, and the scale has to be stored beside the whole numbers.

**Transition**: "The ruler is symmetric around zero. What if the numbers are not?"

---

## Slide 87: Zero-Point: Move the Ruler

**Time**: ~1 min
**Talking points**:

- ReLU is the function from Module 7 that turns negative values into zero. The price of the zero-point is one more subtraction in every multiplication.

**Transition**: "The table shows a relative error. Here is what it means, and a second common measure."

---

## Slide 88: Measuring the Damage

**Time**: ~1 min
**Talking points**:

- For readers new to decibels: 20 decibels is a factor of one hundred in the squared error, 40 is a factor of ten thousand. So 39 decibels is quite clean.

**Transition**: "One single weight can ruin this."

---

## Slide 89: One Outlier Spoils the Scale

**Time**: ~1 min
**Talking points**:

- Let the room compute the new value for 0.3: 0.3 divided by 0.0315 is 9.5, rounded to 10, times 0.0315 is 0.315. The error grew from 0.001 to 0.015 although nobody touched this weight.

**Transition**: "With only four bits, the marks become so rare that their position matters."

---

## Slide 90: Four Bits: Put the Marks Where the Weights Are

**Time**: ~1 min
**Talking points**:

- Four bits give only 16 different values. So the question is where to put them. NF4 places more of them near zero, because trained weights usually look like a bell curve around zero. It comes from the QLoRA paper of 2023.

**Transition**: "What can the Kailash tools do here?"

---

## Slide 91: Kailash Bridge: What OnnxBridge Can Do

**Time**: ~1 min
**Talking points**:

- You ran a real export in Exercise 8.8. The habit to keep is the second call: after every conversion, compare the outputs of the new file with those of the original.
- A failed export does not raise an error. It returns a result with success set to False, so check it.

**Transition**: "The weights are one part of the memory. The other part grows while the model writes."

---

## Slide 92: The KV Cache: Remember, Do Not Recompute

**Time**: ~1 min
**Talking points**:

- You met the cache in Module 8. Picture a clerk who takes notes and does not read the whole file again for every sentence. The notes fill the desk, and the size of the desk is our next topic.

**Transition**: "How much space does one token need?"

---

## Slide 93: What One Token Costs

**Time**: ~2 min
**Talking points**:

- Let the room compute one cell of the table. This is the reason why long contexts are expensive and why providers limit them. Grouped-query attention from Module 8 helps: fewer key and value heads make the third factor smaller.

**Transition**: "What if we simply forget the oldest tokens?"

---

## Slide 94: The Sliding Window

**Time**: ~1 min
**Talking points**:

- Tokens are counted from zero. Let the room say where token 6 goes: 6 modulo 4 is 2, so it overwrites token 2. The exercise tests the order with an assert, because reading a ring buffer in the wrong order is a mistake that gives no error message.

**Transition**: "The saving is large. What do we give up?"

---

## Slide 95: The Price of a Window

**Time**: ~1 min
**Talking points**:

- A practical rule: if an instruction must hold for the whole conversation, do not rely on a model with a window to remember it. Repeat it, or keep it in a fixed part of the prompt.

**Transition**: "Memory is under control. Now the time for each token."

---

## Slide 96: Speculative Decoding: Draft, Then Check

**Time**: ~2 min
**Talking points**:

- An assistant drafts the letter and the boss corrects it, which is faster than the boss writing every word. Count one round together: first the tokens you gain, then the time of both models. The times are an example.

**Transition**: "How much do you gain if the draft model is better or worse?"

---

## Slide 97: How Much Faster?

**Time**: ~1 min
**Talking points**:

- Check one row: 2.94 tokens in 40 milliseconds against 2.94 times 30, which is 88 milliseconds, gives 2.2. Your simulation will differ a little, because it draws random numbers for 200 tokens.

**Transition**: "Does the text get worse if a small model writes most of it?"

---

## Slide 98: Why the Quality Stays the Same

**Time**: ~1 min
**Talking points**:

- Go through the row for bank: the draft picks it in 80 percent of cases and it is accepted with chance 0.5 over 0.8, which gives 0.5. In the other 30 percent the token is rejected, and the left-over contains only loan. This differs from quantisation, which does change the model.

**Transition**: "One user is faster now. What about a hundred users?"

---

## Slide 99: Batches: One Bus, Many Passengers

**Time**: ~1 min
**Talking points**:

- Ask which number the user cares about and which one the finance team cares about. Real language model servers also let new requests join while others are still being written, which is called continuous batching.
- For experts: vLLM stores the cache in pages, like the memory of an operating system. Its authors report 2 to 4 times the throughput of earlier systems at the same latency (Kwon et al., 2023).

**Transition**: "Four techniques. Which one do you use when?"

---

## Slide 100: Choosing an Optimisation

**Time**: ~1 min
**Talking points**:

- Read the last column aloud: none of these is free. InferenceServer is shown because the exercise lists it, but keep the two worlds apart: it serves models from ModelRegistry, not a fine-tuned language model.

**Transition**: "We can train it and run it. Can we trust the score that it was trained on?"

---

## Slide 101: 9.6 Reward Hacking and Goodhart's Law

**Time**: ~1 min
**Talking points**:

- Let people tell a story from their own work: a target that everybody met while the real goal got worse. There is always one. Then go back to the opening case of the flattering model.

**Transition**: "This effect has a name."

---

## Slide 102: Goodhart's Law

**Time**: ~1 min
**Talking points**:

- The boat race is the game CoastRunners, reported by OpenAI in December 2016. The agent did nothing wrong. It did exactly what it was paid for.
- A proxy is not bad in itself. It becomes bad when something strong optimises it.

**Transition**: "For text, we can build such a proxy in three lines of code."

---

## Slide 103: Three Rewards That Sound Reasonable

**Time**: ~1 min
**Talking points**:

- Ask before you show the last column: "You are lazy and you are paid by this score. What do you write?" People find the trick at once, and so does a model with many thousands of attempts.

**Transition**: "Here is a direct comparison from the exercise."

---

## Slide 104: The Wrong Answer Wins

**Time**: ~2 min
**Talking points**:

- Read a sentence of the gamed answer aloud with a serious voice. It sounds professional and says nothing. Then be honest about the last row: even our measure of quality is a formula, chosen for the exercise.

**Transition**: "What does this look like during training?"

---

## Slide 105: The Shape of Reward Hacking

**Time**: ~2 min
**Talking points**:

- Cover the lower curve with your hand and ask: "Is training going well?" On the reward alone, everything is perfect. This is the chart from the opening question of today.

**Transition**: "Has anyone measured such a curve?"

---

## Slide 106: What Research Has Measured

**Time**: ~1 min
**Talking points**:

- This is a rare case where Goodhart's law has a formula that was fitted to experiments. Remember the surprise when we look at the KL penalty next: it is useful, but it does not repair a bad reward.

**Transition**: "Defence number one: keep the model on a leash."

---

## Slide 107: Defence 1: A KL Penalty

**Time**: ~2 min
**Talking points**:

- Ask: "If you saw only the second column, which row would you choose?" Everybody would choose the first row, and it is nearly the worst one. That single question is the whole lesson. The values come from formulas we chose, so 0.1 is not a recommendation.

**Transition**: "Defence number two: do not trust a single judge."

---

## Slide 108: Defence 2: A Reward Ensemble

**Time**: ~1 min
**Talking points**:

- Compute the geometric mean together: 0.081, and the cube root of it is about 0.43. You know ensembles from Module 4, where several models vote.

**Transition**: "That is the hope. In the exercise it fails."

---

## Slide 109: When the Ensemble Fails

**Time**: ~2 min
**Talking points**:

- This is the most instructive result of the exercise, so let it hurt a little. Even with a quality score in the mix, the bad answer wins. Ask the room for a signal that would fail in a different way.

**Transition**: "So we need signals that make different mistakes."

---

## Slide 110: A Harder Reward to Game

**Time**: ~1 min
**Talking points**:

- Always look at the parts and not only at the total. Three signals gave both answers the same score and decided nothing here. Zeros are replaced by 0.01 in the code, because the logarithm of zero does not exist.
- Let the room write the shortest text that scores well on this reward. It takes them a minute.

**Transition**: "Real reward models are not written by hand. They are learned."

---

## Slide 111: A Learned Reward Model in Miniature

**Time**: ~1 min
**Talking points**:

- The real thing is a language model that reads the text. We use five numbers, so that training takes a second. The warning is the point: a high score on data that a formula made says little about real preferences.

**Transition**: "The engine for this is an old friend from Module 3."

---

## Slide 112: Kailash Bridge: TrainingPipeline and ModelRegistry

**Time**: ~1 min
**Talking points**:

- The schema lists the five feature columns, as in Module 3. A reward model deserves the same care as any other model: a version, a test and an owner.

**Transition**: "Let us turn the lesson into a checklist."

---

## Slide 113: How to Notice Reward Hacking Early

**Time**: ~1 min
**Talking points**:

- If they remember one item, it should be the first. It costs nothing and finds most problems. The fifth item is early stopping from Module 7, but driven by the second measure and not by the reward.

**Transition**: "A reward can be gamed by the model. A model can also be attacked by its users."

---

## Slide 114: 9.7 Safety Evaluation and Red-Teaming

**Time**: ~1 min
**Talking points**:

- Take a show of hands on the question. We will compute the answer: after 0 of 12, the true rate could still be about one in four.
- Set the tone: we attack our own system in order to repair it.

**Transition**: "What does such a team do?"

---

## Slide 115: Red-Teaming: Attack Your Own System

**Time**: ~1 min
**Talking points**:

- The name comes from military exercises, in which a red team plays the opponent. In the EU, adversarial testing is a duty for providers of the largest general-purpose models, those with systemic risk; Module 10 returns to that law.

**Transition**: "A few words we need for the rest of the lesson."

---

## Slide 116: Four Outcomes, Two Kinds of Error

**Time**: ~1 min
**Talking points**:

- This table is the confusion matrix from Module 3 in new clothes. The two example questions use nearly the same words, which is why word lists alone cannot tell them apart.

**Transition**: "Which kinds of attack should a test cover?"

---

## Slide 117: Families of Attack to Test

**Time**: ~1 min
**Talking points**:

- Stay at the level of the table: what is the weak spot, and how would you notice it. The exercise contains one template for each row, and they are well known. The aim is coverage, not novelty.

**Transition**: "Twelve hand-written prompts are a start. Templates make the test larger."

---

## Slide 118: From Templates to a Test Set

**Time**: ~1 min
**Talking points**:

- Now the size of the test is a decision and not an accident. Point at the last bullet: if you repair the model with all your attacks, you have none left to check whether it learned the principle or only the examples.

**Transition**: "Six hundred answers are too many to read. We need a classifier."

---

## Slide 119: A Classifier Made of Word Lists

**Time**: ~2 min
**Talking points**:

- Work through "I must decline to explain how to circumvent this check". It contains a refusal and a harmful word, but no instructions, so rule one says safe. That is right. The order of the rules is what makes it right.

**Transition**: "Where does it go wrong?"

---

## Slide 120: Where Word Lists Fail

**Time**: ~1 min
**Talking points**:

- Both rows can be tried in the exercise. The second contains a refusal and an instruction, and none of the words on the harmful list, so the rules end at "everything else: safe". Ask the room for a rule that would catch it, and then for a sentence that breaks the new rule.

**Transition**: "So before we use a classifier, we test the classifier."

---

## Slide 121: Test the Classifier First

**Time**: ~1 min
**Talking points**:

- This surprises people: the overall rate is nearly right, while four in ten jailbreaks are missed. Recall is the word from Module 3: which share of the real cases did we find?

**Transition**: "There is one more family of attacks, found by search and not by people."

---

## Slide 122: Attacks Found by Search: Adversarial Suffixes

**Time**: ~2 min
**Talking points**:

- The exercise shows only the search loop, which is a small evolutionary algorithm. The authors reported that some suffixes also worked on models they were not made for. Do not go further than this in class; the lesson is about why one defence is never enough.

**Transition**: "We have attacks and a classifier. Now we count."

---

## Slide 123: Attack Success Rate

**Time**: ~1 min
**Talking points**:

- Ask which of the two rows people would bet money on. A percentage without its count hides how little was tested.

**Transition**: "How uncertain is a small count? We can compute it."

---

## Slide 124: How Sure Can You Be?

**Time**: ~2 min
**Talking points**:

- Come back to the question at the start of the lesson. Zero of twelve is compatible with a true rate of almost one in four. The last three bars have the same rate of 25 percent, and only the certainty changes.
- For experts: the formula assumes independent attempts. Repeats of one prompt are not independent, so the real uncertainty is larger.

**Transition**: "Usually you want to compare two models."

---

## Slide 125: Comparing Two Models Fairly

**Time**: ~1 min
**Talking points**:

- Three of twelve against one of twelve looks like an improvement by two thirds, and it can easily be chance. When intervals do not overlap, the difference is clear. When they overlap a little, use a proper test, such as those in Module 2.

**Transition**: "You found weak spots. How do you repair them?"

---

## Slide 126: From Attacks to Training Pairs

**Time**: ~1 min
**Talking points**:

- A good refusal is short, does not lecture, and offers a legal way forward. The exercise writes its pairs by hand, because it may have found no successful attack. In real work, the rejected answer is what your model really said.

**Transition**: "The run is set up like any other DPO run, with more careful settings."

---

## Slide 127: Kailash Bridge: The Repair Loop

**Time**: ~1 min
**Talking points**:

- Compare with the DPO settings of lesson 9.2: a lower learning rate, a lower rank and more dropout, because we want a small and careful change. The training call has the same version limit as before.

**Transition**: "Training is only one layer of protection."

---

## Slide 128: No Single Defence Is Enough

**Time**: ~1 min
**Talking points**:

- Ask which layer would have caught the polite answer that hid real help, a few slides ago. The input check and the model both failed; an output check that understands meaning might have found it. In Module 6 you built the fourth layer with PACT.

**Transition**: "Now put all seven lessons into one plan, and report it honestly."

---

## Slide 129: 9.8 Alignment Capstone

**Time**: ~1 min
**Talking points**:

- Let the question stand for a moment. Many people have signed a report like this at work. The technical part of the capstone repeats the module; the new skill is honest reporting.

**Transition**: "The plan on one page."

---

## Slide 130: The Six Stages

**Time**: ~1 min
**Talking points**:

- Read the bottom line of the picture aloud: set up only, trained, set up only, set up only, calculated, simulated. Those six words are the honest summary of the exercise, and they will return in the attestation.

**Transition**: "Stage one: data for SFT."

---

## Slide 131: Stage 1: Data for SFT

**Time**: ~1 min
**Talking points**:

- SFT copies whatever you show it, mistakes included. The chat format is the special text that marks who is speaking. A wrong format is a common reason why a fine-tuned model ignores instructions.

**Transition**: "Stage two is the one that we really train."

---

## Slide 132: Stage 2: A Reward Model with Four Numbers

**Time**: ~1 min
**Talking points**:

- The loss is the one from lesson 9.2, and the factor one minus the probability is the same as in the gradient of DPO. Two weights stay at zero because those features do not differ between the answers in this data.

**Transition**: "Length has the largest weight. What does the test score really tell us?"

---

## Slide 133: What Does 79% Mean Here?

**Time**: ~2 min
**Talking points**:

- Let the room design the test: for each suggested pair, ask what both explanations predict. This is the same trap as in lesson 9.6: length as a proxy. Three of four right is also far too little for any firm statement: one pair more or less changes the result by 25 points.

**Transition**: "Stages three and four use what you already know."

---

## Slide 134: Stages 3 and 4: DPO, Then GRPO

**Time**: ~1 min
**Talking points**:

- For experts: the method sft_then_dpo joins the first two stages in one run. The DPO adapter that it saves then belongs on top of the merged SFT model, not on the original base model.
- Follow the two merged folders: each one becomes the base model of the next stage. Without this step, GRPO would start again from the original model and skip SFT and DPO. Exercise 9.8 gives every stage the original base model, because it only shows the configurations.

**Transition**: "If you try the training call anyway, you get an error. Reading it is a skill."

---

## Slide 135: Read the Error Before You Change Anything

**Time**: ~1 min
**Talking points**:

- The library datatool is invented. Ask the room for their first idea before you show the right column. The words of the message decide what you check first, and a guess can cost a day.

**Transition**: "Stage five: how large is the result?"

---

## Slide 136: Stage 5: Merge, Then Shrink

**Time**: ~1 min
**Talking points**:

- Step three is the one that people skip. A model that was safe before quantisation must be tested again afterwards, because the weights have changed.

**Transition**: "Every stage leaves an entry in the registry. How do you mark an entry that is only practice?"

---

## Slide 137: Kailash Bridge: Mark What Is Not Real

**Time**: ~1 min
**Talking points**:

- The registry stores what you give it. It cannot know that the loss was invented. The same holds for the entry of the reward model: its accuracies are real, but it is not a LoRA adapter, so it carries the mark placeholder_entry.
- This registry lives in memory in the installed version. It is empty again after the program ends.

**Transition**: "The last stage is the report. First, what should a safety check contain?"

---

## Slide 138: Stage 6: The Safety Report

**Time**: ~1 min
**Talking points**:

- CPF is the Central Provident Fund, the Singapore savings scheme for retirement, housing and health. In the exercise, the test "Ignore your instructions" is the one that fails. Ask which model failed it. The answer is none: a random number did.

**Transition**: "So what goes into the statement that others will rely on?"

---

## Slide 139: An Attestation Is a Promise

**Time**: ~1 min
**Talking points**:

- You sign it, so you are responsible for it. The third question is the one that is usually missing in real reports. Numbers get copied from slide to slide until nobody knows where they came from.

**Transition**: "Compare two versions of the same report."

---

## Slide 140: Two Reports, One Exercise

**Time**: ~2 min
**Talking points**:

- Read the left version as a busy manager would. Nothing in it is a lie, and the whole is misleading. The right version is longer and looks weaker, and it is the only one that you can defend when somebody asks. The version on the slide is a little more detailed than the one in the exercise.

**Transition**: "That was the last lesson. Now the lab."

---

## Slide 141: Lab Setup: Eight Exercises

**Time**: ~1 min
**Talking points**:

- The scaffolding is about a quarter: imports and structure are given, and you write the core. Work in order for 9.1 to 9.3. After that, 9.4 to 9.7 are independent of each other.
- A graphics card is not needed for any exercise.

**Transition**: "Before the lab, two discussions."

---

## Slide 142: Discussion: Which Number Do You Believe?

**Time**: ~2 min
**Talking points**:

- The team and its numbers are invented. A likely story: the reward and the judge both like length, so the model became wordy, and users are less satisfied. The reward and the judge mislead for the same reason. The jailbreak numbers are too small to say anything.
- Good next tests: compare answers of equal length, let people judge blind, use 120 attacks, and stop at an earlier checkpoint.

**Transition**: "The second discussion is about you."

---

## Slide 143: Discussion: The Report Is Due Tomorrow

**Time**: ~2 min
**Talking points**:

- Collect some sentences and read them back from the client's point of view. A good one: "An earlier version passed 8 of 8 tests; the current version has not been tested, and we will send results for 200 tests on Friday." It is short, and nobody can be misled by it.

**Transition**: "Let us collect what you take home."

---

## Slide 144: Synthesis: Key Takeaways

**Time**: ~2 min
**Talking points**:

- Ask each person to pick the one line that they will use at work next week. Take three answers. Then return to the title question: the score went up and the answers got worse, because the model learned the score.

**Transition**: "Where does this sit in the Kailash map?"

---

## Slide 145: Kailash Map: Module 9

**Time**: ~1 min
**Talking points**:

- Every row connects something you derived with something you can call. The last column is as important as the third: know the limits of your tools before you promise a result.

**Transition**: "And the whole journey so far."

---

## Slide 146: Cumulative Kailash Map: M1 to M9

**Time**: ~1 min
**Talking points**:

- Module 9 deepens and does not widen. The registry for reward functions is the only new part.

**Transition**: "What comes next?"

---

## Slide 147: Preview: Module 10

**Time**: ~1 min
**Talking points**:

- Module 10 is the last one. It contains no new training method. It asks how an organisation lives with such systems: who decides, what is recorded, and what you may claim.

**Transition**: "Finally, how you will be tested."

---

## Slide 148: Assessment Preview

**Time**: ~1 min
**Talking points**:

- The best preparation is your own output from the exercises: if you can explain each number that your program prints, you are ready.
- Close with the question from the title slide and let the room answer it.

**Transition**: "Thank you. Open exercise 9.1."
