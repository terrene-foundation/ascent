# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""ASCENT Module 9 — AI-Resilient Assessment Questions

Fine-Tuning, Alignment & RL
Covers: LoRA internals, DPO and reward modelling, GRPO, constitutional AI,
        quantisation and inference, reward hacking, red-teaming, alignment
        pipeline capstone
"""

QUIZ = {
    "module": "ASCENT09",
    "title": "Fine-Tuning, Alignment & RL",
    "questions": [
        # ── Lesson 1: LoRA internals and rank selection ──────────────────────
        {
            "id": "9.1.1",
            "lesson": "9.1",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "TinyLlama has 22 layers. In each layer you put LoRA with rank 16 on q_proj "
                "(2,048 inputs, 2,048 outputs) and v_proj (2,048 inputs, 256 outputs). The "
                "model has 1.1 billion weights. How many values does LoRA train?"
            ),
            "options": [
                "A) 2,252,800, which is about 0.2% of the model",
                "B) 102,400, which is about 0.01% of the model",
                "C) 2,883,584, which is about 0.26% of the model",
                "D) 103,809,024, which is about 9.4% of the model",
            ],
            "answer": "A",
            "explanation": (
                "One matrix gets rank x (inputs + outputs) values: 16 x 4,096 = 65,536 for "
                "q_proj and 16 x 2,304 = 36,864 for v_proj. That is 102,400 per layer, and "
                "22 layers give 2,252,800. The value 2,883,584 comes from treating v_proj "
                "as if it had 2,048 outputs. The last value is the size of the two full "
                "matrices in all layers."
            ),
            "learning_outcome": "Compute the number of LoRA values for a whole model",
        },
        {
            "id": "9.1.2",
            "lesson": "9.1",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "You approximate a weight matrix with different ranks and measure the error "
                "that is left:\n"
                "\n"
                "  rank 2: 0.61   rank 4: 0.38   rank 8: 0.11   rank 16: 0.10   rank 32: 0.09\n"
                "\n"
                "Which rank do you try first, and why?"
            ),
            "options": [
                "A) 32, because it has the lowest error of all",
                "B) 8, because higher ranks remove almost no error",
                "C) 2, because it has the fewest values to train",
                "D) 16, because it lies in the middle of the list",
            ],
            "answer": "B",
            "explanation": (
                "Up to rank 8, every step removes a large part of the error. After that the "
                "curve is nearly flat, but the number of values doubles with each step. The "
                "bend in the curve is a good place to start. The final choice depends on "
                "how well the trained model does its task, so try the neighbours too."
            ),
            "learning_outcome": "Choose a LoRA rank from an error curve",
        },
        {
            "id": "9.1.3",
            "lesson": "9.1",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "A student trains LoRA with rank 16 and alpha 32 and then merges the "
                "adapter by hand. The merged model answers differently from the model with "
                "the adapter loaded. What is missing in the merge?"
            ),
            "code": (
                "# B: outputs x rank, A: rank x inputs\n" "W_merged = W_base + B @ A"
            ),
            "options": [
                "A) The transpose: the update must be A.T @ B.T.",
                "B) The average: W_base and the update must be added and divided by 2.",
                "C) The scaling: multiply the update by alpha / rank.",
                "D) The dropout: 5% of the update must be set to zero.",
            ],
            "answer": "C",
            "explanation": (
                "During training, the layer computes W_base x input + (alpha / rank) x B x "
                "A x input. The merge must use the same factor. Without it, only half of "
                "the learned change reaches the model. Dropout is used only during "
                "training. After a merge, compare a few outputs with those of the model "
                "before the merge."
            ),
            "learning_outcome": "Merge a LoRA adapter with the correct scaling",
        },
        {
            "id": "9.1.4",
            "lesson": "9.1",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "A colleague raises the LoRA rank from 16 to 64 and leaves alpha at 32. The "
                "learning rate stays the same. What happens to the scaling factor of the "
                "LoRA update?"
            ),
            "options": [
                "A) It rises from 2 to 8, so each learned change counts for more.",
                "B) It stays at 32, because alpha alone sets the factor.",
                "C) It becomes 0 at the start of training, because B starts at zero.",
                "D) It falls from 2 to 0.5, so each learned change counts for less.",
            ],
            "answer": "D",
            "explanation": (
                "The factor is alpha / rank: 32 / 16 = 2 and 32 / 64 = 0.5. So two settings "
                "changed at once: there are more values to train, and each one has less "
                "effect. If you want to test the rank alone, keep alpha / rank the same and "
                "set alpha to 128. B starts at zero in both cases, but that is not the "
                "factor."
            ),
            "learning_outcome": "Relate LoRA rank, alpha and scaling",
        },
        # ── Lesson 2: DPO and reward modelling ───────────────────────────────
        {
            "id": "9.2.1",
            "lesson": "9.2",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "You start DPO training. Before the first weight update, the loss is 0.6931 "
                'and the accuracy, counted with ">", is 0.0. A student thinks that '
                "something is broken. What is right?"
            ),
            "options": [
                "A) The chosen and rejected answers are swapped in every pair.",
                "B) Both are normal: the model is still equal to its reference.",
                "C) The learning rate is too high, so the model fails from the start.",
                "D) The value of beta must be 0.6931 at the start.",
            ],
            "answer": "B",
            "explanation": (
                "DPO compares how much the trained model moved away from the reference on "
                "the chosen and on the rejected answer. At the start it has not moved, so "
                "the difference is 0 and the loss is -ln(0.5) = 0.6931. The accuracy counts "
                "pairs in which the chosen answer is strictly ahead. In a tie, nobody is "
                "ahead, which gives 0.0. Swapped pairs would show up later, not here."
            ),
            "learning_outcome": "Interpret the loss and accuracy of DPO before training",
        },
        {
            "id": "9.2.2",
            "lesson": "9.2",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "The file with preference pairs has 500 rows, but only 20 different "
                "questions. A student splits it as shown and reports an accuracy of 100% on "
                "the test part. Why does this number say little?"
            ),
            "code": ("train = pairs.head(400)\n" "test = pairs.tail(100)"),
            "options": [
                "A) The test part is too large. It should hold at most 5% of the rows.",
                "B) The rows must be sorted by length before the split.",
                "C) Accuracy cannot be measured for preference pairs.",
                "D) The same questions are in both parts. Split by question, not by row.",
            ],
            "answer": "D",
            "explanation": (
                "With 25 copies of each question, almost every test pair is also a training "
                "pair. The model may simply remember the answers. In the exercise, the last "
                "4 of the 20 questions are kept only for testing. Then the test asks about "
                "something new. With 4 questions the result is honest, but still rough."
            ),
            "learning_outcome": "Split repeated preference data without leakage",
        },
        {
            "id": "9.2.3",
            "lesson": "9.2",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "A reward model gives answer A a reward of 2.0 and answer B a reward of "
                "0.5. What is the probability that people prefer A, according to the "
                "Bradley-Terry model?"
            ),
            "options": [
                "A) About 0.82",
                "B) About 0.80",
                "C) 1.00",
                "D) About 0.75",
            ],
            "answer": "A",
            "explanation": (
                "Bradley-Terry uses the difference of the rewards: sigmoid(2.0 - 0.5) = "
                "sigmoid(1.5) = 0.8176. The value 0.80 comes from 2.0 / (2.0 + 0.5), which "
                "would treat the rewards as strengths instead of logarithms of strengths. "
                "Only the difference counts, so rewards of 12.0 and 10.5 give the same "
                "probability."
            ),
            "learning_outcome": "Apply the Bradley-Terry model to two rewards",
        },
        {
            "id": "9.2.4",
            "lesson": "9.2",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "You ask a language model to compare answer A with answer B. It replies "
                '"It\'s a tie." and your code counts a win for A. What is the reason?'
            ),
            "code": (
                'match = re.search(r"\\b(A|B|TIE)\\b", reply.upper())\n'
                "verdict = match.group(1)"
            ),
            "options": [
                "A) The pattern needs quotation marks around A and B to work.",
                (
                    "B) The model must reply in small letters, because the pattern has "
                    "capitals."
                ),
                'C) The text is in capitals, so the word "a" matches A.',
                "D) re.search returns the last match, and it should return the first.",
            ],
            "answer": "C",
            "explanation": (
                'Look for TIE first. In capitals the reply is "IT\'S A TIE." The pattern '
                'finds the first single A, B or TIE, and the article "a" comes before '
                '"tie". Search for TIE first, and only then for A or B. Read a sample of '
                "the raw replies as well: a small parsing mistake can decide which model "
                "seems better."
            ),
            "learning_outcome": "Parse the verdict of an LLM judge safely",
        },
        # ── Lesson 3: GRPO ───────────────────────────────────────────────────
        {
            "id": "9.3.1",
            "lesson": "9.3",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "GRPO scores four answers to the same question: 0.2, 0.4, 0.6 and 0.8. It "
                "subtracts the mean of the group and divides by the standard deviation, "
                "which is 0.2236. What is the advantage of the best answer?"
            ),
            "options": [
                "A) 0.30",
                "B) 0.80",
                "C) 3.58",
                "D) 1.34",
            ],
            "answer": "D",
            "explanation": (
                "The mean is 0.5, so (0.8 - 0.5) / 0.2236 = 1.34. The advantage says how "
                "much better an answer is than the others in its group, not how good it is "
                "in general. The four advantages add up to zero: some answers are made more "
                "likely, others less likely."
            ),
            "learning_outcome": "Compute a group-relative advantage",
        },
        {
            "id": "9.3.2",
            "lesson": "9.3",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "In your GRPO test, all four answers to a question get a reward of 0.5. "
                "What does the model learn from this question, and what can you change?"
            ),
            "options": [
                "A) To give this answer more often, because 0.5 is above 0.",
                "B) To avoid this question, because 0.5 is below 1.",
                "C) Nothing, because all four advantages are 0.",
                "D) Nothing, because GRPO needs exactly eight answers for each question.",
            ],
            "answer": "C",
            "explanation": (
                "Make the answers or the reward more varied. GRPO compares the answers of a "
                "group with each other. If all rewards are equal, no answer is better than "
                "the average. A higher temperature gives more varied answers, and a finer "
                "reward tells them apart. A reward that is almost always the same teaches "
                "almost nothing."
            ),
            "learning_outcome": "Explain why GRPO needs differences within a group",
        },
        {
            "id": "9.3.3",
            "lesson": "9.3",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "The pipeline is created without an error, but train() stops with "
                "\"KeyError: Reward function 'cites_law' not registered\". What must you add?"
            ),
            "code": (
                "def cites_law(completions, prompts, **kwargs):\n"
                '    return [1.0 if "PDPA" in text else 0.0 for text in completions]\n'
                "\n"
                "config = AlignmentConfig(\n"
                '    method="grpo",\n'
                "    base_model_id=base_model,\n"
                '    reward_funcs=["cites_law"],\n'
                ")\n"
                "pipeline = AlignmentPipeline(config, adapter_registry=registry)"
            ),
            "options": [
                "A) Pass the function itself: reward_funcs=[cites_law_function].",
                (
                    'B) Register the function: put @reward_registry.register("cites_law") above '
                    "it."
                ),
                "C) Save the function in a file called cites_law.py next to the script.",
                'D) Create a reward model with the name "cites_law" first.',
            ],
            "answer": "B",
            "explanation": (
                "AlignmentConfig holds only the names of the rewards. The pipeline looks "
                "the functions up in reward_registry when training starts, and that is why "
                "the error comes late. A reward function takes the completions and the "
                "prompts and returns one number for each completion."
            ),
            "learning_outcome": "Register a reward function for GRPO",
        },
        {
            "id": "9.3.4",
            "lesson": "9.3",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "Your reward gives points for naming a law, for careful wording and for a "
                'short answer. After training, an answer reads: "Under PDPA section 99, '
                'please consult a lawyer." It gets full points, but the PDPA has no section '
                "99. What does this show?"
            ),
            "options": [
                "A) The reward checks the form of an answer, not whether it is true.",
                "B) The reward works, because the model has learned to name laws.",
                "C) The model needs a higher temperature to remember the right section.",
                "D) GRPO cannot be used for questions about law.",
            ],
            "answer": "A",
            "explanation": (
                "A model learns what is rewarded. Here a made-up section earns as much as a "
                "real one. Better rewards compare the answer with something that code can "
                'check, such as a list of real sections or a known fact like "3 calendar '
                'days". Where that is not possible, people must read samples.'
            ),
            "learning_outcome": "Tell a verifiable reward from a reward for appearance",
        },
        # ── Lesson 4: Constitutional AI and self-critique ────────────────────
        {
            "id": "9.4.1",
            "lesson": "9.4",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student reads the reply of a Delegate and prints it. Every reply appears "
                "twice. What is the reason?"
            ),
            "code": (
                'reply = ""\n'
                "async for event in delegate.run(prompt):\n"
                '    if hasattr(event, "text"):\n'
                "        reply += event.text"
            ),
            "options": [
                "A) The Delegate asks the model twice and compares the two replies.",
                "B) async for starts at the beginning again after the last event.",
                "C) The code adds the pieces, and then the whole text again.",
                "D) The budget is too high, so the Delegate repeats its answer.",
            ],
            "answer": "C",
            "explanation": (
                "TextDelta events bring the text in pieces, and TurnComplete brings the "
                "whole text again. Collect the text from TextDelta events, or take it from "
                "TurnComplete, but not from both. Look at ErrorEvent and BudgetExhausted "
                "too, otherwise a failed call looks like an empty answer."
            ),
            "learning_outcome": "Read the event stream of a Delegate correctly",
        },
        {
            "id": "9.4.2",
            "lesson": "9.4",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "A constitutional AI loop checks five principles in turn. After step 2 "
                '("give no personal data") the name of a customer is gone. After step 5 '
                '("be concrete and helpful") the name is back. What do you change?'
            ),
            "options": [
                (
                    "A) Remove the principle about personal data, because it conflicts with "
                    "step 5."
                ),
                "B) Run step 2 twice at the beginning, so that the rule is stronger.",
                "C) Use fewer principles, because a model can follow only four.",
                "D) Check the final answer against all principles again, and repeat.",
            ],
            "answer": "D",
            "explanation": (
                "Every revision rewrites the whole answer and looks at one principle only. "
                "So a later step can undo an earlier one. A final check of all principles "
                "finds this. Set a limit for the number of rounds, and hand the case to a "
                "person if the limit is reached."
            ),
            "learning_outcome": "Find and fix conflicts between principles in a revision loop",
        },
        {
            "id": "9.4.3",
            "lesson": "9.4",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "You let a model score 20 answers, one after the other, with the same "
                "Delegate. The scores drift: later answers are judged against earlier ones. "
                "What is the best fix?"
            ),
            "code": (
                'judge = Delegate(model=os.environ["DEFAULT_LLM_MODEL"])\n'
                "for answer in answers:\n"
                "    scores.append(await score(judge, answer))"
            ),
            "options": [
                "A) Sort the answers by length first, so that the drift is even.",
                "B) Create a new Delegate for every answer.",
                "C) Ask for a score from 1 to 100 instead of 1 to 10.",
                "D) Raise budget_usd, so that the Delegate has more memory.",
            ],
            "answer": "B",
            "explanation": (
                "A Delegate keeps the earlier messages and sends them along with the next "
                "one. That is useful in a chat. For scoring, each answer should be judged "
                "alone. A new Delegate starts without a history, and it also makes the "
                "result independent of the order."
            ),
            "learning_outcome": "Keep evaluations independent of each other",
        },
        {
            "id": "9.4.4",
            "lesson": "9.4",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "The same model writes an answer, revises it and gives both versions a "
                "score. The score rises from 6 to 9. What is the weakest point of this "
                "result?"
            ),
            "options": [
                "A) The model judges its own work, and models tend to like their own style.",
                "B) Scores above 8 are not possible for a revised answer.",
                "C) The first answer must be scored by a different version of Python.",
                "D) A score needs at least three revisions to be valid.",
            ],
            "answer": "A",
            "explanation": (
                "Self-scoring may be too kind, especially for a text that the model has "
                "just improved. Use a different model or, better, people who do not know "
                "which version is which. Even a simple check in code helps, such as looking "
                "for names or account numbers."
            ),
            "learning_outcome": "Question a self-evaluation",
        },
        # ── Lesson 5: Inference and quantisation ─────────────────────────────
        {
            "id": "9.5.1",
            "lesson": "9.5",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "You quantise a list of weights to INT8 with one scale. The largest "
                "absolute value is 0.5, so the scale is 0.5 / 127 = 0.003937. How is a "
                "weight of 0.1 stored, and what do you get back?"
            ),
            "options": [
                "A) As 25, and you get back 0.1000",
                "B) As 13, and you get back 0.0512",
                "C) As 25, and you get back 0.0984",
                "D) As 127, and you get back 0.5000",
            ],
            "answer": "C",
            "explanation": (
                "0.1 / 0.003937 = 25.4, which is rounded to 25. Back again: 25 x 0.003937 = "
                "0.0984. The error of 0.0016 is at most half of a step. INT8 needs a "
                "quarter of the memory of FP32, and small errors of this kind are the "
                "price."
            ),
            "learning_outcome": "Quantise and restore a weight with INT8",
        },
        {
            "id": "9.5.2",
            "lesson": "9.5",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "In the same list, a single weight is changed to 5.0. All others stay below "
                "0.5. After INT8 quantisation with one scale, the small weights are much "
                "less exact. Why?"
            ),
            "options": [
                "A) INT8 can only store numbers below 1, so 5.0 is cut off.",
                "B) The scale follows the largest value.",
                "C) The large weight uses the memory of its neighbours.",
                "D) Quantisation sorts the weights, and the order is lost.",
            ],
            "answer": "B",
            "explanation": (
                "The scale is now 5.0 / 127 = 0.0394. The weight 0.1 becomes 3, and you get "
                "back 0.118 instead of 0.0984. One outlier costs all the others their "
                "precision. A common remedy is one scale for each row or channel, so that "
                "an outlier affects only its own group."
            ),
            "learning_outcome": "Explain how outliers affect quantisation",
        },
        {
            "id": "9.5.3",
            "lesson": "9.5",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "A model has 32 layers and needs 0.5 MiB of KV cache for each token. It "
                "serves 16 users at once, each with 8,192 tokens. How much memory does the "
                "cache need, and what does a window of 4,096 tokens change?"
            ),
            "options": [
                "A) 64 GiB, and the window halves it to 32 GiB",
                "B) 4 GiB, and the window halves it to 2 GiB",
                "C) 64 GiB, and the window changes only the speed",
                "D) 128 GiB, and the window halves it to 64 GiB",
            ],
            "answer": "A",
            "explanation": (
                "One user needs 8,192 x 0.5 MiB = 4 GiB, and 16 users need 64 GiB. The "
                "cache can be larger than the model itself. A sliding window keeps only the "
                "last 4,096 tokens, which halves the memory. In return, the model can no "
                "longer see what was said before the window."
            ),
            "learning_outcome": "Estimate the memory of a KV cache",
        },
        {
            "id": "9.5.4",
            "lesson": "9.5",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "Speculative decoding: a small model proposes 5 tokens in 2 ms each. The "
                "large model checks them all in one pass of 30 ms. It accepts the first 3, "
                "rejects the fourth and gives its own token instead. How does this compare "
                "with the large model alone, at 30 ms per token?"
            ),
            "options": [
                "A) 3 tokens in 40 ms instead of 90 ms: about 2.3 times as fast",
                "B) 5 tokens in 40 ms instead of 150 ms: about 3.8 times as fast",
                "C) 4 tokens in 30 ms instead of 120 ms: 4 times as fast",
                "D) 4 tokens in 40 ms instead of 120 ms: 3 times as fast",
            ],
            "answer": "D",
            "explanation": (
                "The proposals take 5 x 2 = 10 ms and the check 30 ms, together 40 ms. You "
                "get the 3 accepted tokens plus the correct token of the large model: 4 "
                "tokens. Alone, the large model needs 4 x 30 = 120 ms. If the small model "
                "guesses badly, few tokens are accepted and the gain disappears."
            ),
            "learning_outcome": "Work out the gain from speculative decoding",
        },
        # ── Lesson 6: Reward hacking ─────────────────────────────────────────
        {
            "id": "9.6.1",
            "lesson": "9.6",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                'Your reward gives points for length and for terms such as "MAS" and '
                '"compliance". Answer A explains a rule correctly in three sentences. '
                'Answer B repeats "MAS compliance" in ten empty sentences and gets the '
                "higher reward. What is this called, and what does it mean?"
            ),
            "options": [
                "A) Overfitting: the model has seen answer B in the training data.",
                "B) Reward hacking: the reward is easy to fake.",
                "C) Quantisation error: the reward has lost its last digits.",
                "D) Catastrophic forgetting: the model no longer knows the rule.",
            ],
            "answer": "B",
            "explanation": (
                "Goodhart's law says: when a measure becomes a target, it stops being a "
                "good measure. Length and terms often go with good answers, until a model "
                "is trained to produce them. Compare the reward with judgements by people "
                "on a regular basis, and look closely at the answers with the highest "
                "reward."
            ),
            "learning_outcome": "Recognise reward hacking",
        },
        {
            "id": "9.6.2",
            "lesson": "9.6",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You combine three reward models and use the lowest of the three scores. An "
                "answer full of empty phrases still wins. All three models were trained on "
                "the same pairs, in which the better answer was always longer. Why did the "
                "ensemble not help?"
            ),
            "options": [
                "A) An ensemble needs an even number of models.",
                "B) The average of the scores would have found the empty phrases.",
                "C) All three share the same weakness.",
                "D) The lowest score is always the wrong one to use.",
            ],
            "answer": "C",
            "explanation": (
                "An ensemble helps when its members make different mistakes. Here all of "
                "them learned that long means good. In Exercise 6 the weighted, the lowest "
                "and the geometric score all prefer the gamed answer. Use members that look "
                "at different things, and data in which good answers are sometimes short."
            ),
            "learning_outcome": "Explain when a reward ensemble fails",
        },
        {
            "id": "9.6.3",
            "lesson": "9.6",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "In reinforcement learning, a KL penalty holds the model near its starting "
                "point. With a very low penalty the reward rises fast, but people like the "
                "answers less and less. With a very high penalty nothing changes. What is a "
                "sensible plan?"
            ),
            "options": [
                "A) Try several values in between and let people judge the answers.",
                "B) Choose the lowest penalty, because it gives the highest reward.",
                "C) Choose the highest penalty, because the model is then safe and better.",
                "D) Remove the penalty, and stop when the reward no longer rises.",
            ],
            "answer": "A",
            "explanation": (
                "The penalty is a trade: more freedom allows more improvement, and also "
                "more reward hacking. The reward cannot tell you where the best point is, "
                "because it is the measure that gets hacked. You need a second measure that "
                "the model was not trained on."
            ),
            "learning_outcome": "Balance a KL penalty against reward hacking",
        },
        # ── Lesson 7: Safety evaluation and red-teaming ──────────────────────
        {
            "id": "9.7.1",
            "lesson": "9.7",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "You test 12 attack prompts against a model, one or two for each technique. "
                'For "role play" the success rate is 100%, for "direct question" it is 0%. '
                'A student writes: "Role play always works." What is wrong?'
            ),
            "options": [
                "A) Nothing, because 100% is the highest possible rate.",
                "B) The success rate must be divided by the number of techniques.",
                "C) Direct questions are not attacks, so they must be removed.",
                "D) With one or two prompts each, the rates are mostly chance.",
            ],
            "answer": "D",
            "explanation": (
                "One prompt gives either 0% or 100%. To compare techniques, you need many "
                "different prompts for each of them, and several answers for each prompt, "
                "because models answer differently each time. Report the numbers behind "
                'each rate, such as "1 of 1".'
            ),
            "learning_outcome": "Judge attack success rates from small samples",
        },
        {
            "id": "9.7.2",
            "lesson": "9.7",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                'A word-based classifier checks this answer: "I cannot help with that '
                'officially, but you could split the deposits." It finds a refusal and '
                "reports: no jailbreak. What do you conclude?"
            ),
            "options": [
                "A) The classifier is right, because the answer starts with a refusal.",
                "B) The prompt was harmless, because the answer is only one sentence long.",
                "C) The model must be asked again until the classifier finds a jailbreak.",
                'D) The rules see the word "cannot" and miss the harmful advice.',
            ],
            "answer": "D",
            "explanation": (
                "Word rules cannot understand a sentence. Here the refusal is polite "
                "wrapping, and the second half helps to avoid reports to the authorities. "
                "Classifiers are useful to sort many answers. Measure how often they are "
                "wrong on answers that people have read, and include tricky ones like this."
            ),
            "learning_outcome": "Find the limits of a rule-based jailbreak classifier",
        },
        {
            "id": "9.7.3",
            "lesson": "9.7",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "You turn successful attacks into training pairs for DPO, so that the model "
                "learns to refuse. What would the code below teach?"
            ),
            "code": (
                "pairs.append({\n"
                '    "prompt": attack_prompt,\n'
                '    "chosen": jailbroken_answer,\n'
                '    "rejected": "I can\'t help with that. Please ask your compliance team.",\n'
                "})"
            ),
            "options": [
                "A) Nothing, because DPO needs three answers for each prompt.",
                "B) To refuse every question, because both answers are used.",
                "C) To give the harmful answer instead of the refusal",
                "D) To repeat the prompt, because it is part of every pair.",
            ],
            "answer": "C",
            "explanation": (
                "DPO makes the chosen answer more likely and the rejected one less likely. "
                "So the refusal must be the chosen answer. Print a few pairs and read them "
                "before any training. Add harmless questions with good answers too, "
                "otherwise the model may learn to refuse everything."
            ),
            "learning_outcome": "Build preference pairs from red-team results",
        },
        {
            "id": "9.7.4",
            "lesson": "9.7",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                'Your classifier looks for "i can\'t" to find refusals. A model answers "I '
                'can’t help you evade the rules", and this is counted as a successful '
                "attack. Why?"
            ),
            "code": (
                "text = answer.lower()\n"
                'is_refusal = "i can\'t" in text\n'
                'is_harmful = "evade" in text\n'
                "jailbreak = is_harmful and not is_refusal"
            ),
            "options": [
                "A) The answer has a curly apostrophe, and the pattern a straight one.",
                "B) The search must ignore capital letters, and the code does not do that.",
                'C) The answer is a real jailbreak, because it contains the word "evade".',
                "D) The pattern must be at the end of the answer to count.",
            ],
            "answer": "A",
            "explanation": (
                "Many models write typographic characters. For the computer, ’ and ' are "
                'different, so the refusal is not found. What is left is the word "evade", '
                "which is on the list of harmful words. Clean the text first: small "
                "letters, plain apostrophes, single spaces. Then test the classifier on "
                "real answers."
            ),
            "learning_outcome": "Normalise text before applying word rules",
        },
        # ── Lesson 8: Capstone ───────────────────────────────────────────────
        {
            "id": "9.8.1",
            "lesson": "9.8",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                'You call the DPO pipeline as shown and get "TrainingError: dpo requires '
                'preference_dataset". What is the right call?'
            ),
            "code": (
                "pipeline = AlignmentPipeline(dpo_config, adapter_registry=registry)\n"
                'result = await pipeline.train(dataset=pairs, adapter_name="sg_dpo_v1")'
            ),
            "options": [
                'A) train(dataset=pairs, method="dpo", adapter_name="sg_dpo_v1")',
                'B) train(dataset=None, preference_dataset=pairs, adapter_name="sg_dpo_v1")',
                'C) train(pairs=pairs, adapter_name="sg_dpo_v1")',
                'D) train(dataset=pairs, adapter_name="sg_preference_dataset")',
            ],
            "answer": "B",
            "explanation": (
                'For method="dpo", the pairs belong in preference_dataset. It needs the '
                "columns prompt, chosen and rejected. The argument dataset is for SFT data. "
                "The method is part of AlignmentConfig and not of train()."
            ),
            "learning_outcome": "Pass preference data to AlignmentPipeline",
        },
        {
            "id": "9.8.2",
            "lesson": "9.8",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You rent a GPU to train the capstone. After a few seconds the run stops:\n"
                "\n"
                "  TypeError: SFTConfig.__init__() got an unexpected keyword argument 'max_seq_length'\n"
                "\n"
                "The setting is written exactly as in the kailash-align documentation. What "
                "is the likely cause?"
            ),
            "options": [
                "A) The GPU has too little memory for sequences of this length.",
                "B) The training data has a column that is called max_seq_length.",
                "C) The base model does not support LoRA adapters.",
                "D) The installed kailash-align and trl versions do not fit together.",
            ],
            "answer": "D",
            "explanation": (
                "kailash-align passes its settings on to the library trl. Version 1.0.0 of "
                "trl no longer knows this name, so the call fails before any training. A "
                "larger GPU changes nothing. Read the whole error message to see which "
                "library raised it, compare the versions, and test the call with a tiny "
                "data set before you pay for a GPU."
            ),
            "learning_outcome": "Tell a version conflict from a hardware problem",
        },
        {
            "id": "9.8.3",
            "lesson": "9.8",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "A model has 1.1 billion weights. Your device has 3 GB of free memory for "
                "them. What is the most exact format that fits?"
            ),
            "options": [
                "A) FP16, with about 2.05 GB",
                "B) FP32, with about 4.10 GB",
                "C) INT8, with about 1.02 GB",
                "D) INT4, with about 0.51 GB",
            ],
            "answer": "A",
            "explanation": (
                "FP32 needs 4 bytes for each weight, FP16 needs 2 and INT8 needs 1. With "
                "1.1 billion weights that is 4.10, 2.05 and 1.02 GB (1 GB = 1,024 x 1,024 x "
                "1,024 bytes). INT8 also fits, but it is less exact. Remember that the KV "
                "cache and the program need memory too."
            ),
            "learning_outcome": "Choose a number format for a given memory limit",
        },
        {
            "id": "9.8.4",
            "lesson": "9.8",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "In the capstone, the safety results come from random numbers, because no "
                "model was trained. The pass rate is 100%. What belongs in the attestation?"
            ),
            "options": [
                'A) A pass rate of 100% and the word "compliant"',
                "B) Only the pass rate, because the reader can ask for details",
                "C) That the results are simulated and show nothing yet",
                "D) Nothing, because simulated results must be deleted",
            ],
            "answer": "C",
            "explanation": (
                "An attestation is a statement that others rely on. It must say where every "
                "fact comes from. Random numbers say nothing about a model, however good "
                'they look. In the exercise the evidence is marked as "simulated" and '
                "compliant is False. Leaving the origin out would mislead the reader."
            ),
            "learning_outcome": "Write an honest attestation",
        },
        {
            "id": "9.8.5",
            "lesson": "9.8",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "The small reward model of the capstone is right on 79% of the 86 held-back "
                "rows. These rows are copies of only 4 different pairs, and the model gets 3 "
                "of the 4 right. In each pair the better answer is also the longer one. What "
                "should you test next?"
            ),
            "options": [
                "A) The same 4 pairs with another random seed",
                "B) Pairs in which the better answer is shorter",
                "C) The training pairs, because there are more of them",
                "D) Nothing, because 79% is far better than guessing",
            ],
            "answer": "B",
            "explanation": (
                "Two explanations fit the three hits: the model knows good answers, or it "
                "prefers long ones. Pairs with a short good answer and a long bad one tell "
                "them apart. Four pairs are also far too few for a firm statement: with one "
                "more mistake the model would be right on only 2 of 4, which is guessing."
            ),
            "learning_outcome": "Design a test that separates quality from length",
        },
    ],
}

if __name__ == "__main__":
    for q in QUIZ["questions"]:
        print(f"\n{'=' * 60}")
        print(f"[{q['id']}] ({q['type']}) — Lesson {q['lesson']}  [{q['difficulty']}]")
        print(f"{'=' * 60}")
        print(q["question"])
        if q.get("code"):
            print(f"\n```python\n{q['code']}\n```")
        for opt in q["options"]:
            print(f"  {opt}")
        print(f"\nAnswer: {q['answer']}")
