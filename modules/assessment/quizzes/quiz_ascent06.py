# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""ASCENT Module 6 — AI-Resilient Assessment Questions

Alignment, Governance, RL & Deployment
Covers: SFT and LoRA, DPO, RL (PPO), adapter merging, PACT governance,
        governed agents, governance at scale, capstone deployment
"""

QUIZ = {
    "module": "ASCENT06",
    "title": "Alignment, Governance, RL & Deployment",
    "questions": [
        # ── Lesson 1: SFT fine-tuning ────────────────────────────────────────
        {
            "id": "6.1.1",
            "lesson": "6.1",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student plans supervised fine-tuning (SFT) of a model with 1.1 billion "
                "parameters on a GPU with 16 GB of memory. The estimate for the settings "
                "below says that one batch needs more memory than that. Which change makes "
                "the batch fit and still learns from 32 examples per weight update?"
            ),
            "code": (
                "config = AlignmentConfig(\n"
                '    method="sft",\n'
                '    base_model_id=os.environ["SFT_BASE_MODEL"],\n'
                "    lora=LoRAConfig(rank=16, alpha=32),\n"
                "    sft=SFTConfig(\n"
                "        per_device_train_batch_size=32,\n"
                "        gradient_accumulation_steps=1,\n"
                "        max_seq_length=2048,\n"
                "        gradient_checkpointing=False,\n"
                "    ),\n"
                ")"
            ),
            "options": [
                (
                    "A) Lower the LoRA rank from 16 to 4, because the adapter fills most of the "
                    "memory."
                ),
                'B) Change method to "sft_lora", which loads only part of the base model.',
                "C) Raise learning_rate, so that training needs fewer batches in memory.",
                (
                    "D) Set per_device_train_batch_size=2, gradient_accumulation_steps=16 and "
                    "gradient_checkpointing=True."
                ),
            ],
            "answer": "D",
            "explanation": (
                "Each batch holds 32 texts of up to 2,048 tokens, and training keeps the "
                "values of every layer for all of them. A batch of 2 needs far less memory. "
                "Adding up the gradients of 16 small batches gives 2 x 16 = 32 examples per "
                "update, as before. Gradient checkpointing saves more memory by computing "
                "some values again instead of keeping them, so it is slower. The adapter "
                'itself is tiny. There is no method called "sft_lora": method="sft" already '
                "uses the LoRA settings in lora=LoRAConfig(...)."
            ),
            "learning_outcome": (
                "Fit SFT into GPU memory with batch size, gradient accumulation and "
                "checkpointing"
            ),
        },
        {
            "id": "6.1.2",
            "lesson": "6.1",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "In Exercise 1 you adapt two parts of TinyLlama with LoRA at rank 16: "
                "q_proj (2,048 inputs, 2,048 outputs) and v_proj (2,048 inputs, 256 "
                "outputs). How many values does LoRA train in each part of one layer?"
            ),
            "options": [
                "A) 65,536 for each of them, because the rank is the same",
                "B) 262,144 for q_proj and 32,768 for v_proj",
                "C) 65,536 for q_proj and 36,864 for v_proj",
                "D) 32,768 for q_proj and 4,096 for v_proj",
            ],
            "answer": "C",
            "explanation": (
                "LoRA adds two matrices: A has rank x inputs values and B has outputs x "
                "rank values, so the total is rank x (inputs + outputs). For q_proj that is "
                "16 x (2,048 + 2,048) = 65,536, against 2,048 x 2,048 = 4,194,304 values in "
                "the full matrix: 64 times fewer. For v_proj it is 16 x (2,048 + 256) = "
                "36,864, against 524,288: about 14 times fewer. The saving depends on the "
                "shape of the matrix, not only on the rank."
            ),
            "learning_outcome": "Work out how many values LoRA trains for a given rank and matrix shape",
        },
        {
            "id": "6.1.3",
            "lesson": "6.1",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "After Exercise 1 you print the adapter that you registered:\n"
                "\n"
                "  Name: sg_domain_sft_v1\n"
                "  Stage: staging\n"
                "  Path: ./sft_output/sg_domain_sft_v1\n"
                "\n"
                "A teammate wants to use this adapter to answer questions today. What do "
                "you tell them?"
            ),
            "options": [
                (
                    "A) Go ahead. The registry stores the trained weights and loads them when "
                    "asked."
                ),
                "B) Not yet. There are no weights at that path, because we did not train.",
                (
                    'C) Go ahead, but first promote the adapter to "production", which trains '
                    "it."
                ),
                'D) Not yet. An adapter in "staging" is locked until 24 hours have passed.',
            ],
            "answer": "B",
            "explanation": (
                "AdapterRegistry keeps facts about an adapter: its name, version, stage, "
                "base model, LoRA settings, metrics and path. It does not hold the weights "
                "and does not check that the path exists. In Exercise 1 the losses are made "
                "up and nothing was trained. Only a training run would write the weights."
            ),
            "learning_outcome": "Explain what AdapterRegistry records and what training must still produce",
        },
        # ── Lesson 2: Preference alignment ───────────────────────────────────
        {
            "id": "6.2.1",
            "lesson": "6.2",
            "type": "architecture_decision",
            "difficulty": "intermediate",
            "question": (
                "Your team has 8,000 preference pairs (a chosen and a rejected answer for "
                "each question) and nobody with reinforcement learning experience. You want "
                "a model that explains credit decisions in simpler words. Why is DPO a "
                "better first choice than RLHF with PPO?"
            ),
            "options": [
                (
                    "A) DPO learns from the pairs directly, without a reward model or a PPO "
                    "loop."
                ),
                (
                    "B) DPO needs no preference pairs, so the 8,000 pairs can be kept for "
                    "testing."
                ),
                "C) DPO always gives a better model than RLHF, whatever the data.",
                (
                    "D) DPO trains the reward model and the policy together, so it needs two "
                    "GPUs instead of three."
                ),
            ],
            "answer": "A",
            "explanation": (
                "RLHF first trains a reward model on the pairs, and then improves the "
                "language model with PPO against that reward. Each step can fail in its own "
                "way. DPO turns the same pairs into one classification-like loss on the "
                "language model itself. That makes it simpler, not always better: you still "
                "have to compare the answers before and after."
            ),
            "learning_outcome": "Choose between DPO and RLHF for a given team and data set",
        },
        {
            "id": "6.2.2",
            "lesson": "6.2",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You use a stronger model as a judge, as described in Exercise 2. It "
                "compares your aligned model with the base model on 50 questions. You ask "
                "about every question twice and swap the order of the two answers the "
                'second time. In 82 of the 100 comparisons the judge picks "Response A", '
                "the one shown first. What should you do?"
            ),
            "options": [
                "A) Report that the aligned model wins 82% of the time.",
                "B) Count only the questions where the same model wins in both orders.",
                (
                    "C) Show the aligned model first every time, so that the result is "
                    "consistent."
                ),
                "D) Train the aligned model for longer, because 82% is below 100%.",
            ],
            "answer": "B",
            "explanation": (
                "The judge favours the first position. Each model was shown first exactly "
                "50 times. A fair judge would pick the first position about half of the "
                "time, so 82% shows position bias. It says nothing about which model is "
                "better. When the same model wins in both orders, position cannot explain "
                "the win. Exercise 2 names two more biases to watch for: a liking for long "
                "answers and for answers in the judge's own style."
            ),
            "learning_outcome": "Detect position bias in an LLM-as-judge comparison",
        },
        {
            "id": "6.2.3",
            "lesson": "6.2",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "A team trained a model with DPO and the settings below. In their pairs the "
                "chosen answers are short and the rejected ones are long. The trained model "
                "now leaves out facts that people need. The team wants it to stay closer to "
                "the model they started from. What should they change?"
            ),
            "code": (
                "config = AlignmentConfig(\n"
                '    method="dpo",\n'
                "    base_model_id=base_model,\n"
                "    dpo=DPOConfig(beta=0.01, num_train_epochs=2),\n"
                "    lora=LoRAConfig(rank=16, alpha=32),\n"
                ")"
            ),
            "options": [
                (
                    "A) Lower beta further, for example to 0.001, so that the model changes "
                    "less."
                ),
                "B) Set beta to 0, which switches the preference data off.",
                "C) Raise beta, for example to 0.1, so that moving away costs more.",
                (
                    "D) Leave beta alone and raise learning_rate, because beta only sets the "
                    "training speed."
                ),
            ],
            "answer": "C",
            "explanation": (
                "In DPO, beta says how strongly the trained model is held near the "
                "reference model, which is the model you started from. With a low beta it "
                "may move far away to satisfy the pairs, here by making answers shorter and "
                "shorter. A higher beta keeps more of the original behaviour. Also look at "
                "the data: if every chosen answer is short, the pairs teach shortness."
            ),
            "learning_outcome": (
                "Tune DPO beta to balance preference learning against drift from the base "
                "model"
            ),
        },
        {
            "id": "6.2.4",
            "lesson": "6.2",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "Two adapters from the same base model show these training results: DPO "
                'train_loss = 0.35, and SFT train_loss = 0.38. A teammate says, "DPO is '
                'better, because its loss is lower." What is wrong with that?'
            ),
            "options": [
                "A) Nothing is wrong: the lower loss always marks the better model.",
                "B) A higher loss is better for DPO, so SFT is the worse model.",
                "C) Only the learning rates can be compared, not the losses.",
                "D) The two losses measure different things.",
            ],
            "answer": "D",
            "explanation": (
                "DPO loss scores a choice between two answers. SFT loss scores the "
                "prediction of each next word. They are on different scales. To find the "
                "better model, give both the same questions and judge the answers."
            ),
            "learning_outcome": "Explain why SFT and DPO losses cannot rank two models",
        },
        # ── Lesson 3: Reinforcement learning ─────────────────────────────────
        {
            "id": "6.3.1",
            "lesson": "6.3",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "In Exercise 3, RLTrainer reports a mean reward for PPO from the 10 "
                "evaluation episodes it plays by default. The (s, S) rule and the random "
                "policy are scored on 100 episodes by your own evaluate_policy function. "
                "Why does the exercise load the trained agent and score it again with "
                "evaluate_policy?"
            ),
            "options": [
                "A) So that all three policies face the same 100 episodes.",
                (
                    "B) Because the reward from RLTrainer is always too high and must be "
                    "corrected."
                ),
                (
                    "C) Because loading the agent again continues its training for 100 more "
                    "episodes."
                ),
                "D) Because PPO gives a different reward unit from the other two policies.",
            ],
            "answer": "A",
            "explanation": (
                "Demand in the inventory environment is random, so a policy can look good "
                "because it met easy days. evaluate_policy starts from a fixed seed, so "
                "every policy meets the same demand. Ten episodes are also a small sample. "
                "After this step the means and the spreads can be compared fairly."
            ),
            "learning_outcome": "Compare RL policies fairly by scoring them on the same episodes",
        },
        {
            "id": "6.3.2",
            "lesson": "6.3",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student changes one line in the step() method of the inventory "
                "environment. After 50,000 training steps the PPO agent earns less money "
                "than the random policy: it orders 50 units on every day. What is the "
                "cause?"
            ),
            "code": (
                "revenue = sold * 10.0\n"
                "holding_cost = self.stock * 0.50\n"
                "stockout_penalty = stockout * 5.0\n"
                "order_cost = order_qty * 3.0\n"
                "\n"
                "reward = holding_cost + stockout_penalty + order_cost - revenue"
            ),
            "options": [
                "A) The sign is wrong: the reward is high when the shop loses money.",
                "B) gamma=0.99 is too high, so the agent cannot see the cost of an order.",
                "C) The agent needs more steps; every agent is worse than random at first.",
                "D) PPO cannot learn from rewards that are below zero.",
            ],
            "answer": "A",
            "explanation": (
                "The agent makes the reward as large as it can, whatever the reward says. "
                "Here costs count as good and revenue counts as bad. The correct line is "
                "reward = revenue - holding_cost - stockout_penalty - order_cost. Negative "
                "rewards are fine; what matters is that better results give higher rewards. "
                "Before a long training run, call env.step() a few times by hand and check "
                "that a good day scores higher than a bad day."
            ),
            "learning_outcome": "Find a reward design fault from the behaviour of a trained agent",
        },
        {
            "id": "6.3.3",
            "lesson": "6.3",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "PPO limits how far one update can go. In Exercise 3, clip_range is 0.2. "
                "For one action the new policy is 1.5 times as likely to choose it as the "
                "old policy (ratio 1.5), and the advantage of the action is +2. Which value "
                "goes into the PPO objective for this action?"
            ),
            "options": [
                "A) 3.0, because the ratio is multiplied by the advantage",
                "B) 2.4, because the ratio is first cut to 1.2",
                "C) 1.6, because the ratio is cut to 0.8",
                "D) 0.4, because the advantage is multiplied by the clip range",
            ],
            "answer": "B",
            "explanation": (
                "The result is the smaller of 3.0 and 2.4. PPO uses min(ratio x advantage, "
                "clipped ratio x advantage). The ratio 1.5 is clipped to the range 0.8 to "
                "1.2, which gives 1.2. The two values are 1.5 x 2 = 3.0 and 1.2 x 2 = 2.4, "
                "and PPO takes the smaller one. Above a ratio of 1.2 there is nothing more "
                "to gain, so one update cannot push the policy too far."
            ),
            "learning_outcome": "Compute the clipped PPO objective for one action",
        },
        {
            "id": "6.3.4",
            "lesson": "6.3",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "The (s, S) rule in Exercise 3 uses s = 20 and S = 60. The code is:\n"
                "\n"
                "  if stock < s:\n"
                "      return min(int(S - stock), 50)\n"
                "  return 0\n"
                "\n"
                "How many units does it order when the stock is 12, and when it is 20?"
            ),
            "options": [
                "A) 48 units, and then 40 units",
                "B) 50 units, and then 40 units",
                "C) 48 units, and then 0 units",
                "D) 8 units, and then 0 units",
            ],
            "answer": "C",
            "explanation": (
                "At a stock of 12, the rule fires because 12 < 20, and it orders up to 60: "
                "60 - 12 = 48, which is below the limit of 50. At a stock of 20, the test "
                "20 < 20 is false, so it orders nothing. A simple rule like this is a "
                "baseline. PPO is worth its cost only if it beats the baseline on the same "
                "episodes."
            ),
            "learning_outcome": "Trace a simple inventory rule that serves as the baseline for RL",
        },
        # ── Lesson 4: Model merging ──────────────────────────────────────────
        {
            "id": "6.4.1",
            "lesson": "6.4",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "A student wants one model that has both the SFT adapter and the DPO "
                "adapter in it, and writes the code below. What happens, and what does "
                "AdapterMerger really do?"
            ),
            "code": (
                "merger = AdapterMerger(adapter_registry=registry)\n"
                'path = await merger.merge("sg_domain_sft_v1", "sg_domain_dpo_v1")'
            ),
            "options": [
                "A) It works: AdapterMerger averages the two adapters with equal weights.",
                "B) It works, but only the DPO adapter is kept, because it is named last.",
                (
                    'C) It fails because an adapter must be in the "production" stage before a '
                    "merge."
                ),
                "D) It fails. merge() takes one adapter and adds it to its base model.",
            ],
            "answer": "D",
            "explanation": (
                "The signature is merge(adapter_name, version=None, output_dir=None), so "
                "the second name is read as a version number. It adds one adapter to its "
                "base model: W_merged = W_base + (alpha / rank) x B x A. Merging several "
                "adapters with methods such as TIES or DARE is not part of the SDK. To get "
                "both kinds of training in one adapter, train it twice, first with SFT and "
                "then with DPO, and merge the result."
            ),
            "learning_outcome": "Describe what AdapterMerger merges and how to combine SFT with DPO",
        },
        {
            "id": "6.4.2",
            "lesson": "6.4",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "DARE combines adapters after it removes many of their values at random and "
                "scales up the rest. You use a drop probability of 0.75. One value of 0.02 "
                "is kept. What does it become, and why?"
            ),
            "options": [
                "A) 0.02, because kept values are not changed",
                "B) 0.005, because only a quarter of the value is used",
                "C) 0.015, because the value is multiplied by the drop probability",
                "D) 0.08, so that the expected size of the adapter stays the same",
            ],
            "answer": "D",
            "explanation": (
                "DARE multiplies each kept value by 1 / (1 - p). With p = 0.75 that is 1 / "
                "0.25 = 4, and 4 x 0.02 = 0.08. Only a quarter of the values survive, each "
                "four times as large, so on average the total change to the model is the "
                "same as before."
            ),
            "learning_outcome": "Apply the DARE rescaling rule",
        },
        {
            "id": "6.4.3",
            "lesson": "6.4",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "You merge three adapters with TIES. After the trimming step, all three "
                "still have a value for the same weight: +0.30, -0.10 and -0.15. Which "
                "value does TIES use for this weight?"
            ),
            "options": [
                "A) -0.125, because two of the three adapters are negative",
                "B) +0.30, because the positive side is larger in total",
                "C) +0.017, the average of all three values",
                "D) 0, because the adapters disagree about the sign",
            ],
            "answer": "B",
            "explanation": (
                "TIES elects the sign with the larger total size: 0.30 on the positive side "
                "against 0.10 + 0.15 = 0.25 on the negative side. It then averages only the "
                "values that have the elected sign, which leaves 0.30. A plain average "
                "gives about 0.017: the adapters nearly cancel each other out, and that is "
                "the problem TIES tries to avoid."
            ),
            "learning_outcome": "Apply the sign election step of TIES",
        },
        {
            "id": "6.4.4",
            "lesson": "6.4",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                'Your registry has two versions of the adapter "sg_domain_sft". Version 1 '
                'is in "production", and version 2 is new and still in "staging". A service '
                "uses the line below, and users complain about strange answers. What is the "
                "cause?"
            ),
            "code": 'adapter = await registry.get_adapter("sg_domain_sft")',
            "options": [
                'A) Without a stage, it returns the newest version. Add stage="production".',
                (
                    "B) get_adapter returns the oldest version, so the service uses version 1. "
                    'Add version="2".'
                ),
                "C) get_adapter merges both versions. Delete version 1 first.",
                (
                    'D) get_adapter returns nothing for adapters in "staging". Promote version '
                    "2."
                ),
            ],
            "answer": "A",
            "explanation": (
                "AdapterRegistry.get_adapter(name) returns the latest version, whatever its "
                'stage. get_adapter(name, stage="production") returns the latest version in '
                'that stage. A new version starts in "staging" so that you can test it '
                "before anyone depends on it. This helps only if the service asks for the "
                "production stage."
            ),
            "learning_outcome": "Use adapter stages so that a service loads only an approved version",
        },
        # ── Lesson 5: PACT governance ────────────────────────────────────────
        {
            "id": "6.5.1",
            "lesson": "6.5",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "In Exercise 5 you ask the engine about the junior data scientist:\n"
                "\n"
                '  verdict = engine.verify_action(role_addr["junior_data_scientist"], "train_model")\n'
                "\n"
                'verdict.level is "blocked". Which reason does the engine give?'
            ),
            "options": [
                "A) The role has CONFIDENTIAL clearance, and training a model needs SECRET.",
                "B) The role is a person, and only roles marked as agents may act.",
                (
                    'C) "train_model" is not in the list of allowed actions in the role\'s '
                    "envelope."
                ),
                (
                    "D) The engine blocks every action on the first call and allows it on the "
                    "second."
                ),
            ],
            "answer": "C",
            "explanation": (
                'The operating envelope of this role allows "profile_data" and '
                '"evaluate_model". Any other action is blocked, and verdict.reason says so '
                "and shows the list. Clearance is a different check: it decides which "
                "information a role may read, and you test it with check_access."
            ),
            "learning_outcome": "Read a PACT verdict and tell envelopes from clearances",
        },
        {
            "id": "6.5.2",
            "lesson": "6.5",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "In the organisation of Exercise 5, a student gives an envelope to every "
                "role except the compliance officer. The verdict surprises them: it is "
                '"auto_approved". Why, and what is the fix?'
            ),
            "code": (
                'verdict = engine.verify_action(role_addr["compliance_officer"], "deploy_model")\n'
                "print(verdict.level)   # auto_approved"
            ),
            "options": [
                "A) Compliance officers are always allowed to act. No fix is needed.",
                'B) The engine is in development mode. Create it with mode="production".',
                "C) No envelope covers this role, so no limit applies. Set one.",
                (
                    "D) verify_action must be awaited. Without await it always returns "
                    '"auto_approved".'
                ),
            ],
            "answer": "C",
            "explanation": (
                "An envelope is the list of limits. If a role has none, and no role above "
                'it in the organisation has one, the engine answers "No envelope '
                'constraints -- action permitted". set_role_envelope sets one. Give every '
                "role an envelope before you let it act. An envelope with an empty list of "
                "allowed actions blocks everything. GovernanceEngine has no mode setting, "
                "and verify_action is an ordinary function, not an async one."
            ),
            "learning_outcome": "Give every role an envelope, because a missing envelope means no limit",
        },
        {
            "id": "6.5.3",
            "lesson": "6.5",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "compile_org turns the YAML of Exercise 5 into addresses. The junior data "
                "scientist gets the address D1-R1-R1. What does this address say?"
            ),
            "options": [
                "A) Do step 1, then review it twice: D is Do and R is Review.",
                "B) The role reports to the head of the first department.",
                (
                    "C) The role is in the first department and has clearance level 1 in two "
                    "areas."
                ),
                "D) It is the first data set, first row, first record.",
            ],
            "answer": "B",
            "explanation": (
                "In a PACT address, D is Department, T is Team and R is Role. D1-R1 is the "
                "head of the first department, the senior data scientist. D1-R1-R1 is the "
                "first role that reports to that head. Because the address shows who stands "
                "above a role, the engine can follow the chain of responsibility from any "
                "agent up to a person."
            ),
            "learning_outcome": "Read a PACT address made of Department, Team and Role",
        },
        {
            "id": "6.5.4",
            "lesson": "6.5",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                'The senior data scientist may use "train_model", "evaluate_model" and '
                '"profile_data". The senior now defines an envelope for the junior with the '
                'actions "profile_data" and "deploy_model". What does '
                "engine.set_role_envelope do?"
            ),
            "options": [
                "A) It raises MonotonicTighteningError and saves nothing.",
                (
                    'B) It saves the envelope but removes "deploy_model" from it without '
                    "telling you."
                ),
                (
                    'C) It saves the envelope, and "deploy_model" is then allowed for both '
                    "roles."
                ),
                (
                    "D) It saves the envelope, and the junior must ask a person before each "
                    "deployment."
                ),
            ],
            "answer": "A",
            "explanation": (
                'The senior does not hold "deploy_model". An envelope can only become '
                "tighter on its way down. The person who defines it cannot give away a "
                "permission that they do not have themselves. The engine compares the new "
                "envelope with the envelope of the defining role and refuses it. If the "
                'junior really needs "deploy_model", a role that holds this permission has '
                "to grant it."
            ),
            "learning_outcome": "Apply monotonic tightening when one role defines the envelope of another",
        },
        # ── Lesson 6: Governed agents ────────────────────────────────────────
        {
            "id": "6.6.1",
            "lesson": "6.6",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "The agent in Exercise 6 may use three actions, and the same three tools "
                "are registered. It now calls:\n"
                "\n"
                '  governed.execute_tool("deploy_model", _tool_fn=deploy)\n'
                "\n"
                "What happens?"
            ),
            "options": [
                "A) deploy runs, and the call is marked so that someone can check it later.",
                "B) The call returns None and the agent goes on without an error.",
                "C) The engine registers the tool with a cost of 0 and then runs deploy.",
                "D) GovernanceBlockedError is raised, and deploy never runs.",
            ],
            "answer": "D",
            "explanation": (
                "PactGovernedAgent refuses every tool that was not registered with "
                "register_tool. This is called default deny. The check comes before the "
                "tool function is called, so nothing has happened yet when the error is "
                'raised. If you registered "deploy_model", the call would still be blocked, '
                "because the action is not in the envelope."
            ),
            "learning_outcome": "Predict how PactGovernedAgent treats a tool that was never registered",
        },
        {
            "id": "6.6.2",
            "lesson": "6.6",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student registers a tool and calls it. The action is in the envelope, "
                "yet the second line below raises a ValueError. What is missing?"
            ),
            "code": (
                'governed.register_tool("profile_data", cost=0.1, resource="credit_data")\n'
                'result = governed.execute_tool("profile_data")'
            ),
            "options": [
                'A) An approval: governed.execute_tool("profile_data", approved=True)',
                'B) The cost: governed.execute_tool("profile_data", cost=0.1)',
                'C) The function to run: execute_tool("profile_data", _tool_fn=profile)',
                'D) An await: the call must be await governed.execute_tool("profile_data")',
            ],
            "answer": "C",
            "explanation": (
                "register_tool tells PACT the name, the cost and the resource of a tool, "
                "but not how to run it. execute_tool first checks the rules and then calls "
                "the function that you pass as _tool_fn. It takes no arguments, so wrap a "
                "call that needs some in a lambda. The cost belongs in register_tool, and "
                "execute_tool is not async."
            ),
            "learning_outcome": "Run a registered tool through PactGovernedAgent",
        },
        {
            "id": "6.6.3",
            "lesson": "6.6",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "An agent holds the governance context from Exercise 6 and tries to give "
                "itself more rights:\n"
                "\n"
                '  governed.context.role_address = "D1-R1"\n'
                "\n"
                "What stops it?"
            ),
            "options": [
                (
                    "A) The assignment works, but PACT changes the value back after a few "
                    "seconds."
                ),
                "B) The context is frozen, so the assignment raises an error.",
                "C) The assignment works, and the audit trail records it as a violation.",
                "D) Python does not allow attributes to be read from outside a class.",
            ],
            "answer": "B",
            "explanation": (
                "The assignment raises FrozenInstanceError. GovernanceContext is a snapshot "
                "of what the role may do, and it cannot be changed after it is made. The "
                "agent gets this snapshot, not the engine, so it has no method to grant "
                "itself a clearance or a wider envelope. Only code that holds the engine "
                "can do that, and your design decides which code that is."
            ),
            "learning_outcome": "Explain how a frozen context stops an agent from widening its own rights",
        },
        {
            "id": "6.6.4",
            "lesson": "6.6",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "You write an automated test to show that governance works. The agent must "
                'not be able to run "deploy_model". Which test proves the most?'
            ),
            "options": [
                "A) Run the agent and check that the program does not crash.",
                (
                    'B) Replace the engine with a fake one that always answers "blocked", and '
                    "expect the block."
                ),
                (
                    'C) Check that "deploy_model" is written in the YAML file of the '
                    "organisation."
                ),
                (
                    "D) Expect GovernanceBlockedError, and also check that the tool function "
                    "was never called."
                ),
            ],
            "answer": "D",
            "explanation": (
                "Use pytest.raises(GovernanceBlockedError) around execute_tool, and pass a "
                "tool function that adds an entry to a list. Afterwards the list must still "
                "be empty. The error shows that the call was refused, and the empty list "
                "shows that the refusal came before any damage. A fake engine tests only "
                "the fake. A program that does not crash may have deployed the model."
            ),
            "learning_outcome": (
                "Write a governance test that checks both the refusal and the missing side "
                "effect"
            ),
        },
        {
            "id": "6.6.5",
            "lesson": "6.6",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "An envelope has FinancialConstraintConfig(max_spend_usd=5.0, "
                "requires_approval_above_usd=3.0). An allowed tool is registered with "
                "cost=4.50. What does execute_tool do?"
            ),
            "options": [
                "A) It raises GovernanceHeldError, because a person must approve this cost.",
                "B) It runs the tool, because $4.50 is below the limit of $5.00.",
                "C) It raises GovernanceBlockedError, because $4.50 is above $3.00.",
                (
                    "D) It runs the tool and writes a warning, because $4.50 is close to the "
                    "limit."
                ),
            ],
            "answer": "A",
            "explanation": (
                "PACT compares the cost of the call with both limits. Above $5.00 the call "
                "is blocked. Above $3.00 it is held, which means that it waits for a "
                "person, and execute_tool raises GovernanceHeldError. Without the approval "
                "limit, a call above 80% of the maximum ($4.00) would be flagged: it runs "
                "and a warning is written."
            ),
            "learning_outcome": "Tell the verdicts auto_approved, flagged, held and blocked apart",
        },
        # ── Lesson 7: Governance at scale ────────────────────────────────────
        {
            "id": "6.7.1",
            "lesson": "6.7",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "In Exercise 7 the risk officer has TOP_SECRET clearance and owns the audit "
                "logs, which are TOP_SECRET. Even so, this call is refused:\n"
                "\n"
                '  engine.check_access(role_addr["risk_officer"], audit_logs, TrustPosture.SUPERVISED)\n'
                "\n"
                "Why?"
            ),
            "options": [
                "A) Owners are never allowed to read the items that they own.",
                "B) TOP_SECRET items cannot be read by anyone while an audit trail is kept.",
                "C) The risk officer has no envelope, so every check is refused.",
                "D) The SUPERVISED posture caps every role at CONFIDENTIAL.",
            ],
            "answer": "D",
            "explanation": (
                "The trust posture says how independently a role is working at the moment. "
                "The engine uses the lower of two levels: the clearance of the role and the "
                "cap of the posture. SUPERVISED stops at CONFIDENTIAL, DELEGATING at "
                "SECRET, and only AUTONOMOUS allows TOP_SECRET. The envelope is not part of "
                "check_access."
            ),
            "learning_outcome": "Combine clearance and trust posture to predict an access decision",
        },
        {
            "id": "6.7.2",
            "lesson": "6.7",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "A role in the risk department has TOP_SECRET clearance. It asks for a "
                "PUBLIC report that belongs to the pipeline supervisor in another "
                'department. check_access refuses: "No access path found". What does this '
                "tell you?"
            ),
            "options": [
                "A) TOP_SECRET roles may read only TOP_SECRET items.",
                "B) PUBLIC items can be read only by roles without a clearance.",
                "C) The role also needs a path to the owner.",
                "D) The report was deleted, so there is no path to the file.",
            ],
            "answer": "C",
            "explanation": (
                "Clearance alone is not enough. check_access asks two questions. Is the "
                "clearance high enough for the item? And is there a path from the role to "
                "the owner: the same branch of the organisation, a KnowledgeSharePolicy, or "
                "a bridge? Here the answer to the second question is no. To allow the "
                "access, create a sharing policy with engine.create_ksp that names both "
                "units and the highest level that may be shared."
            ),
            "learning_outcome": "Explain why access needs both a clearance and a path to the owner",
        },
        {
            "id": "6.7.3",
            "lesson": "6.7",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student builds an engine for the multi-agent pipeline and lets it check "
                "40 actions. Afterwards they look for the audit trail and find no records. "
                "What is the reason?"
            ),
            "code": "engine = GovernanceEngine(loaded.org_definition)",
            "options": [
                "A) Only blocked actions are recorded, and all 40 actions were allowed.",
                "B) The engine keeps an audit trail only if you give it a store.",
                (
                    "C) The records are written when verify_audit_integrity is called for the "
                    "first time."
                ),
                "D) Records are kept in the YAML file, and the student deleted that file.",
            ],
            "answer": "B",
            "explanation": (
                "Without a store, it writes nothing down. Exercise 7 creates the engine "
                'with store_backend="sqlite" and a file path in store_url. The engine then '
                "writes down clearance grants, envelopes, every verify_action verdict and "
                "every refused check_access. Decide this before the system goes live: "
                "records of past decisions cannot be added later."
            ),
            "learning_outcome": "Set up GovernanceEngine so that it keeps an audit trail",
        },
        {
            "id": "6.7.4",
            "lesson": "6.7",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                'An auditor asks: "How would you notice if somebody deleted a record from '
                'the middle of the audit trail?" Which answer describes the SQLite audit '
                "trail of the engine?"
            ),
            "options": [
                (
                    "A) Each record also covers the hash of the one before it, so the chain "
                    "breaks."
                ),
                (
                    "B) The database file is read-only, so the operating system prevents the "
                    "deletion."
                ),
                (
                    "C) The engine keeps three copies and restores the record from the other "
                    "two."
                ),
                (
                    "D) The number of records is printed in the YAML file and compared every "
                    "hour."
                ),
            ],
            "answer": "A",
            "explanation": (
                "A hash is a short fingerprint of some data. Every record stores a hash of "
                "its own content joined with the hash of the record before it. If a record "
                "in the middle is changed or removed, the chain breaks at that place. "
                "verify_audit_integrity() checks the chain and returns False with a message "
                "that names the entry. The chain does not prevent a change; it makes the "
                "change visible."
            ),
            "learning_outcome": "Explain how a hash chain makes changes to an audit trail visible",
        },
        {
            "id": "6.7.5",
            "lesson": "6.7",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "Three workers have the same kind of envelope. For one task, the feature "
                'worker also needs the action "profile_data", which is not in its envelope. '
                "A student wants to add it with a TaskEnvelope. Why does this fail, and "
                "what works?"
            ),
            "options": [
                (
                    "A) A TaskEnvelope works only for costs. Use a KnowledgeSharePolicy for "
                    "actions."
                ),
                (
                    "B) A TaskEnvelope applies to all workers at once. Create a second team "
                    "first."
                ),
                (
                    "C) A TaskEnvelope needs TOP_SECRET clearance. Raise the clearance of the "
                    "worker."
                ),
                (
                    "D) It can only narrow the role. The supervisor must set a new role "
                    "envelope."
                ),
            ],
            "answer": "D",
            "explanation": (
                "set_task_envelope raises MonotonicTighteningError if the task envelope "
                "allows more than the role envelope that it belongs to. Its purpose is the "
                "opposite: for one task, and until a set time, it takes rights away. To add "
                "a right, the supervisor sets a new role envelope with set_role_envelope. "
                'That works here, because the supervisor holds "profile_data". Afterwards '
                "the supervisor can set the old envelope again."
            ),
            "learning_outcome": "Choose between a role envelope and a task envelope",
        },
        # ── Lesson 8: Capstone ───────────────────────────────────────────────
        {
            "id": "6.8.1",
            "lesson": "6.8",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "In the capstone, a student writes this function and registers it with "
                "Nexus. The verdict is right, but a reviewer rejects the code. Why?"
            ),
            "code": (
                "async def score_application(application_id: str) -> dict:\n"
                "    result = await server.predict(\n"
                '        model_name="credit_default_production",\n'
                "        features=load_features(application_id),\n"
                "    )\n"
                '    verdict = gov_engine.verify_action(agent_addr, "predict_default")\n'
                '    if verdict.level != "auto_approved":\n'
                '        return {"allowed": False, "reason": verdict.reason}\n'
                '    return {"allowed": True, "prediction": result.prediction}'
            ),
            "options": [
                "A) verify_action must come from Nexus, not from the governance engine.",
                "B) The function needs a second copy for each of the three channels.",
                "C) The model runs before the permission is checked.",
                "D) The features must be sent as a list, not as a dictionary.",
            ],
            "answer": "C",
            "explanation": (
                'Ask PACT first and act only if the verdict is "auto_approved". In the '
                "student's version the prediction is already made when the answer is "
                '"blocked". For a prediction that wastes work; for an action such as a '
                "payment it would be too late. The version in Exercise 8 returns the reason "
                "and stops before it calls the model."
            ),
            "learning_outcome": "Put the governance check before the action that it controls",
        },
        {
            "id": "6.8.2",
            "lesson": "6.8",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "The capstone registers score_application once with Nexus, and it can then "
                "be used through the API, the command line and MCP. The PACT check is "
                "inside score_application. A teammate wants to move the check into the web "
                "page that calls the API. What would go wrong?"
            ),
            "options": [
                "A) Nexus would refuse to start, because a handler must contain a check.",
                "B) Calls from the command line and from MCP would skip the check.",
                "C) The check would run three times for every call.",
                "D) Nothing: all three channels go through the web page.",
            ],
            "answer": "B",
            "explanation": (
                "Nexus offers the same function through three channels. A check inside the "
                "function runs for every caller. A check in the web page protects only the "
                "people who use the web page. For the same reason, every new handler needs "
                "its own check: PACT does not watch functions that never ask it."
            ),
            "learning_outcome": "Place the governance check where every channel must pass it",
        },
        {
            "id": "6.8.3",
            "lesson": "6.8",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "A regulator asks three questions about the full platform. Which version of "
                "the credit model is in production, and what did it score? Which adapter "
                "was used, and from which base model? Which actions were refused last week? "
                "Where do you look?"
            ),
            "options": [
                (
                    "A) ModelRegistry, then AdapterRegistry, then the audit trail in the sqlite "
                    "store"
                ),
                (
                    "B) InferenceServer, then ModelRegistry, then the YAML file of the "
                    "organisation"
                ),
                "C) AdapterRegistry for all three, because it lists every version",
                (
                    "D) The audit trail for all three, because it records everything that "
                    "Kailash does"
                ),
            ],
            "answer": "A",
            "explanation": (
                "ModelRegistry keeps each model version with its stage and its metrics. "
                "AdapterRegistry keeps each adapter with its base model, LoRA settings and "
                "training method. The governance engine writes verdicts to its audit trail "
                "if it was created with a store. The YAML file says who may do what; it "
                "does not say what happened."
            ),
            "learning_outcome": "Name the component that answers each question about a governed ML platform",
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
