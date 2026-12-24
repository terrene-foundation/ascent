# Module 10: AI Governance, Safety & Enterprise — Speaker Notes

Total time: ~180 minutes (3 hours)

---

## Slide 1: Module 10

**Time**: ~1 min
**Talking points**:

- Let the question stand for a moment. This is the last module of the Advanced Certificate and of the whole programme.
- "For nine modules you made models better. Today you learn to answer for them: who may use them, what they reveal, how they fail, and what you can prove."
- If beginners look confused: "A fast car needs brakes, a seat belt and a driver with a licence. Today is about those three."
- If experts look bored: "Keep one question in mind all day: which of your claims about a model could you defend with evidence?"

**Transition**: "Let us look back at how far you have come."

---

## Slide 2: Recap: The Journey So Far

**Time**: ~1 min
**Talking points**:

- Do not teach any module again. Point to the right-hand column: these are the parts that come back today.
- "If one row looks unfamiliar, note it now and look at that module's README tonight. Every idea is explained again briefly when we need it."
- If beginners look confused: "You do not need to remember every formula. You need the ideas in the right-hand column, and we repeat them."

**Transition**: "Two of these modules matter most today: Module 6 and Module 9."

---

## Slide 3: Recap: Two Ideas You Already Have

**Time**: ~1 min
**Talking points**:

- PACT is the governance framework of Kailash. If someone missed Module 6: an envelope is a job description that a program can check.
- Module 6 taught how to put one agent under rules. Module 10 teaches how to design the rules for a system in production.
- "An attestation is only as good as its evidence. We come back to that sentence at the very end."
- If experts look bored: "The step from M6 to M10 is from enforcing a policy to deciding which policy is needed, and proving that it held."

**Transition**: "Which tools have you used so far?"

---

## Slide 4: Kailash Engines So Far

**Time**: ~1 min
**Talking points**:

- "No new engine today. The new skill is to combine engines you know, and to know what each one does not do."
- Name the ones we use most: DriftMonitor watches data, ModelRegistry keeps versions, InferenceServer answers requests, PACT checks permissions.
- If beginners look confused: "Think of these boxes as tools in a workshop. Today you build one complete piece of furniture."

**Transition**: "Why does this matter outside the classroom? A true story from this year."

---

## Slide 5: Opening Case: The Regulator Asks Questions

**Time**: ~2 min
**Talking points**:

- Tell it as a story: a letter arrives, and it asks how you secure your model, who outside your company has tested it, and how you watch it after release.
- We name no companies, because the Commission's speech names none. As of 24 December 2026 we found no fine under the Act.
- A wrong or misleading answer to such a request can itself be fined. So the quality of your records matters.
- If beginners look confused: "Imagine a health inspector at a restaurant. The first visit is questions. The kitchen that keeps records answers them in an hour."
- If experts look bored: "Requests for information to providers of general-purpose models rest on Article 91 of the Act. The first tool of a regulator is documentation, which is why today is about evidence."

**Transition**: "Would you be ready to answer such a letter?"

---

## Slide 6: Would You Be Ready to Answer?

**Time**: ~1 min
**Talking points**:

- Ask the room: "Which of these four rows could your organisation answer this week?" Let two or three people reply.
- The fourth row is ours. Privacy was not one of the three topics, but every data protection authority asks it.
- If beginners look confused: "The right-hand column is the plan for today."

**Transition**: "And note that the rules themselves move."

---

## Slide 7: The Dates Moved Once Already

**Time**: ~2 min
**Talking points**:

- Green steps already apply. Amber steps are still to come. "High-risk uses" are things like hiring and credit scoring. "High-risk products" are products that already need safety approval, such as medical devices.
- Many articles on the web still show the old dates. If a student quotes August 2026 for high-risk systems, they read a page from before July 2026.
- One more ban, on AI that makes intimate images without consent, started on 2 December 2026.
- If beginners look confused: "You do not have to learn the dates. Learn that they exist, that they change, and where to look them up."
- If experts look bored: "In Exercise 10.6 the rules are data, not code. That design choice pays off exactly when an amendment like this arrives."

**Transition**: "Here is the plan for the day."

---

## Slide 8: Module 10 Roadmap

**Time**: ~1 min
**Talking points**:

- Read only the right-hand column aloud. Eight questions, eight exercises.
- Rough times: 10.1 takes about 25 minutes, the other lessons 15 to 20 each, and the close about 20.
- If beginners look confused: "When you get lost, come back to the question of the lesson. Everything on the slides answers it."

**Transition**: "One idea connects all eight."

---

## Slide 9: The Red Thread: Claim and Evidence

**Time**: ~1 min
**Talking points**:

- This is the most important slide of the opening. "Governance means verifiable claims, not good intentions."
- Promise the class: by the end they can ask all five questions about their own capstone, and the honest answer will include some gaps.
- If experts look bored: "Each row has a formal version: audit records, k-anonymity, equalised odds with counts, a certified radius, and a predicate over dated artefacts."

**Transition**: "We start with the first question: who may do what?"

---

## Slide 10: 10.1 Multi-Organisation Governance

**Time**: ~1 min
**Talking points**:

- Stay with the story: the inspector needs the model's documents. The bank must not hand over its customers' files. Both are right.
- "Neither organisation controls the other. So neither can simply write rules into the other's system."
- If beginners look confused: "Two companies, two sets of house rules, and one door between them. This lesson is about the door."

**Transition**: "First, the grammar that PACT uses to name people and agents."

---

## Slide 11: PACT: Every Role Has an Address

**Time**: ~1 min
**Talking points**:

- PACT is the Kailash governance framework. You write the organisation in a YAML file, and compile_org() turns it into addresses.
- Read one address aloud: "D1-R1-T1-R1: department 1, its head, team 1, the head of that team." Add another R and you have somebody who reports to that head, such as an AI agent.
- For every agent you can name the person above it. That is the whole point.
- If beginners look confused: "An address is like a postal address: country, city, street. Reading it backwards tells you who is responsible."
- If experts look bored: "The grammar is structural: an R must follow every D and T, so no unit can exist without a head. Module 10 asks you to defend who answers for whom, not only to compile it."

**Transition**: "The engine uses these addresses to decide."

---

## Slide 12: PACT GovernanceEngine

**Time**: ~2 min
**Talking points**:

- The engine loads the organisation and answers two questions. verify_action: may this role do this action? check_access: may this role read this item?
- The code leaves out one step: before the last block, the envelope of the agent was set. The slide "Setting an Envelope in Code" shows that call.
- verify_action returns one of four levels: auto_approved, flagged, held or blocked. Held means that a person must decide.
- By default the engine keeps no audit records. With store_backend="sqlite" it writes them to a file.
- If beginners look confused: "It is a doorman with a list. The doorman only helps if your code sends everybody through that door."
- If experts look bored: "An ordinary function call decides, so the check happens before the action. The engine cannot see an action that your code never asks about."

**Transition**: "The second question, reading, depends on clearance."

---

## Slide 13: Clearance: Who May Read What

**Time**: ~1 min
**Talking points**:

- Two different questions: the level says how sensitive, the compartment says about what. A senior auditor may read audit logs at SECRET and still have no business with customer files.
- You grant a clearance to a role. It does not follow from the rank of the role.
- If beginners look confused: "A hospital badge: the colour says how far you may go, the ward name says where."

**Transition**: "But the badge is not the only limit. How much we trust the agent today also counts."

---

## Slide 14: Trust Posture Caps the Clearance

**Time**: ~2 min
**Talking points**:

- Work one example: a data protection officer has TOP_SECRET clearance. At the posture SUPERVISED the effective clearance is only CONFIDENTIAL. In Exercise 10.3 this officer is refused for exactly this reason.
- SUPERVISED is the default. If a check refuses more than you expect, look at the posture first.
- If beginners look confused: "You may own a sports car, but with a learner's licence you still may not drive alone."
- If experts look bored: "Clearance is slow to change and belongs to the role. Posture is quick to change and belongs to the situation. After an incident, lower the posture, not the clearance."

**Transition**: "Comparing two levels sounds trivial. There is a trap in it."

---

## Slide 15: The Text Trap: Comparing Levels

**Time**: ~1 min
**Talking points**:

- Let the class put the two lists side by side and find the one word that changed its place.
- The exercise compares the levels, not their .value. Look for the comment in the code.
- If beginners look confused: "Sorting clothes sizes alphabetically gives L, M, S. The computer does not know what the words mean."

**Transition**: "The engine does this comparison for you. It also asks who owns the item."

---

## Slide 16: Who Owns the Item?

**Time**: ~1 min
**Talking points**:

- A knowledge item is anything that somebody may want to read: a file, a prediction, a set of weights. You describe it with a name, a level, an owner and, if needed, topics.
- Read the two rows of the table aloud. The analyst and the agent work in the same department. With the agent as owner that does not help the analyst. With the department as owner it does.
- "Path" only means that the relationship fits. The clearance must be high enough as well.
- If beginners look confused: "A letter addressed to you is for you. A letter addressed to the whole department is for everyone in it."
- If experts look bored: "Choosing the owner is a design decision. One role as owner is the strict choice, and sharing then needs a rule that somebody wrote."

**Transition**: "The owner is one of the things that check_access looks at. Here are all its steps."

---

## Slide 17: Five Steps of check_access

**Time**: ~2 min
**Talking points**:

- Step 4 is about structure. A head sees what is owned below. A colleague in another department sees nothing, unless a policy or a bridge says so.
- A sharing policy opens one unit to another. A bridge links two named roles. Both have a highest level that they let through.
- "Refuse is the default. Access needs a reason, refusal does not."
- In Exercise 10.2, hospital B is refused hospital A's data at step 5, not because of compartments.
- If beginners look confused: "Level, topic, relationship. All three must fit."
- If experts look bored: "The decision object carries step_failed. Log it: a refusal at step 2 is a clearance problem, a refusal at step 5 is an organisation problem."

**Transition**: "All this works inside one organisation. Now we have two."

---

## Slide 18: Two Organisations, Two Engines

**Time**: ~1 min
**Talking points**:

- Each side compiles its own YAML file and keeps its own audit records. Nothing is shared by accident, because nothing is shared at all.
- The box in the middle is not a PACT engine. An engine knows only its own organisation, so the rule between the two is code that you write.
- If beginners look confused: "Two houses with their own keys, and a written agreement about what is passed over the fence."
- If experts look bored: "Role addresses are local, like room numbers. When you write down who asked, always write the organisation beside the address."

**Transition**: "What does such an agreement contain?"

---

## Slide 19: A Knowledge Sharing Policy

**Time**: ~1 min
**Talking points**:

- Point out the direction. The bank shares with the regulator. Nothing here lets the bank read the regulator's files.
- ASCENT Bank does not exist. MAS is a real regulator, but its departments, roles and clearances in the exercise are made up, and so are the numbers in the conditions.
- The exercise prints the conditions and says itself that they are not enforced: its check looks at the topics and the clearance, not at notice or approval. Ask the class who would have to check the notice period in real life.
- If beginners look confused: "It is a visitor's pass: which rooms, for how long, and who signed it."

**Transition**: "Now the check itself, as three questions in a row."

---

## Slide 20: Checking a Request Across the Border

**Time**: ~2 min
**Talking points**:

- Read the set operations aloud: & means "in both", - means "in the first but not in the second".
- "bridge" is the exercise's own dictionary: the sharing policy between the two organisations. It is not the bridge between two roles from step 4 of check_access.
- The second test is the important one for safety. A new topic that nobody thought about is refused, not allowed.
- If beginners look confused: "Three locks on one door. You need all three keys."
- If experts look bored: "Allow = (compartments subset of permitted) and (compartments disjoint from restricted) and (effective clearance >= classification). The restricted list is redundant logically, but it gives a clearer reason in the log."

**Transition**: "Let us run a few requests by hand."

---

## Slide 21: A Cross-Border Request, by Hand

**Time**: ~2 min
**Talking points**:

- The example is made up. In Exercise 10.1 you do the same with four items of ASCENT Bank. Predict its results before you run it.
- Cover the two right-hand columns and let the class work out each cell. In row two, look at the posture of the reviewer: SUPERVISED stops at CONFIDENTIAL.
- "Should the hospital add the canteen topic?" Yes, if somebody needs it. Adding it is a decision that somebody makes.
- If beginners look confused: "Ask two questions for each cell: may this topic cross at all? And is this person's level high enough today?"

**Transition**: "So much for reading. Now for doing, and for passing power on."

---

## Slide 22: Operating Envelopes Only Get Tighter

**Time**: ~2 min
**Talking points**:

- Monotonic means: in one direction only. Each step down the chain may remove permissions and may not add any.
- An envelope has five dimensions: Financial, Operational, Temporal, Data Access and Communication. The exercise uses the operational one, a list of allowed actions.
- Fail-closed means that in doubt the answer is no. Your part: an envelope for every role, and a check before every action.
- If beginners look confused: "You can lend somebody the key to one room of your house. You cannot lend them a key to your neighbour's house."
- If experts look bored: "set_role_envelope raises MonotonicTighteningError if the child is wider. A good extension of the exercise: give the CEO an envelope too, then try to pass on more than it allows."

**Transition**: "Here is the chain from the exercise."

---

## Slide 23: A Chain of Delegation

**Time**: ~1 min
**Talking points**:

- Let the class compare the two lists. Two actions disappeared: writing the report and delegating further.
- An agent that could delegate could hand its power to other agents. The officer kept that action.
- If experts look bored: "Delegation moves authority, not accountability. If the agent errs inside its envelope, the envelope was wrong, and the officer wrote it."

**Transition**: "This is how an envelope looks in code."

---

## Slide 24: Setting an Envelope in Code

**Time**: ~1 min
**Talking points**:

- Three parts: who sets the envelope (defining_role_address), for whom (target_role_address), and the limits.
- PactGovernedAgent puts the check in front of each tool. It contains no language model. A tool that you did not register is refused.
- max_spend_usd limits each single action, not the total.
- If beginners look confused: "The first block writes the job description. The last three lines give the worker a door that checks it."
- If experts look bored: "execute_tool raises GovernanceBlockedError or GovernanceHeldError before your function runs. Module 6 used the same calls. The exercise calls verify_action directly, to show the verdict itself."

**Transition**: "What happens when an agent tries more than it may?"

---

## Slide 25: Breach Simulation

**Time**: ~1 min
**Talking points**:

- The last row matters for AI agents. The agent receives a frozen context: it can read its own limits but cannot write to them.
- "Test the refusals, not only the successes. A system that allows everything passes every happy-path test."
- If beginners look confused: "A block-list needs you to imagine every bad idea. An allow-list needs you to know only the good ones."

**Transition**: "And who will know about these attempts tomorrow?"

---

## Slide 26: Audit Trail: What Gets Logged

**Time**: ~2 min
**Talking points**:

- The hash is a fingerprint of the record. If somebody edits an old record, its fingerprint no longer fits the chain.
- Slow down at "empty is valid". A report that says "audit integrity: VALID" with zero entries proves nothing.
- Read the record on the left aloud, field by field: who, what, which verdict, why.
- If beginners look confused: "A diary with numbered pages. You can see if a page was torn out, but not what you never wrote."
- If experts look bored: "The trail holds verdicts, not the inputs and outputs of the model. If your auditors need those, log them yourself, and mind that this log then contains personal data."

**Transition**: "One more failure, and it is a human one."

---

## Slide 27: Delegation Without a Decision

**Time**: ~1 min
**Talking points**:

- Dereliction is a failure of the one who delegates, not of the one who does the task. Copying your own envelope to the agent is quick, and it is no decision.
- PACT also logs a warning when an envelope equals that of the role above.
- Every "held" verdict needs a person at the other end. The address tells you whom to ask. Sending the message is your code.
- If beginners look confused: "Giving the intern all your passwords is not delegation. It is giving up."

**Transition**: "You can now say who may do what, even across two organisations. Next: can they learn together without sharing data?"

---

## Slide 28: 10.2 Federated Learning with Privacy

**Time**: ~1 min
**Talking points**:

- The exercise uses card transactions as a stand-in for patient records, split into three made-up "hospitals". Say so, or students will look for the patients.
- "Two ideas in this lesson: federated learning moves the training. Differential privacy hides the individual. You need both."
- If beginners look confused: "Three cooks improve one recipe by posting their changes, and nobody shows their kitchen."

**Transition**: "First, the movement."

---

## Slide 29: Send the Model, Not the Data

**Time**: ~1 min
**Talking points**:

- Follow the arrows: purple goes out, green comes back. No arrow carries a patient record.
- The hospitals are called clients in the literature. In the exercise there are three clients, and in 10.8 they are three banks.
- If beginners look confused: "The exam paper travels to the students. The students do not travel to the exam."
- If experts look bored: "This is horizontal federated learning: same columns, different rows. If the parties hold different columns about the same people, you need vertical federated learning, which is a different protocol."

**Transition**: "How does the server combine three sets of weights?"

---

## Slide 30: Federated Averaging (FedAvg)

**Time**: ~2 min
**Talking points**:

- Do the sum on the board, one weight at a time: 1.5 plus 1.5 is 3, and 0 plus 1 is 1.
- Every hospital must start the round from the same shared weights. In the code that is warm_start=True plus setting the weights by hand.
- If beginners look confused: "It is how you compute a class average from two tutorial groups of different size."
- If experts look bored: "With one local gradient step per round, FedAvg equals ordinary gradient descent on the pooled data. More local steps save communication and bring the problem on the next slide."

**Transition**: "The formula hides one difficulty: hospitals are not alike."

---

## Slide 31: When the Hospitals Are Not Alike

**Time**: ~1 min
**Talking points**:

- IID means independent and identically distributed: all rows drawn from the same pot. Real clients never are.
- The scaling shortcut in the exercise is honest but unrealistic, and the code says so.
- If beginners look confused: "Three people push a table in slightly different directions. If each pushes for a long time before looking up, the table ends up nowhere."
- If experts look bored: "FedProx adds (mu/2) times the squared distance to the global weights (Li et al., 2020). SCAFFOLD corrects the drift with control variates (Karimireddy et al., 2020)."

**Transition**: "In code, one round is short."

---

## Slide 32: One Round in Code

**Time**: ~1 min
**Talking points**:

- Walk through the loop: send, train, collect, average.
- The scores in this part of the exercise are measured on the training rows of a small, easy sample. They do not say how the model would do on new data, and the exercise prints that warning.
- If beginners look confused: "Two loops: the outer one counts rounds, the inner one visits the hospitals."

**Transition**: "No record left any hospital. So is privacy solved?"

---

## Slide 33: Weights Can Leak

**Time**: ~1 min
**Talking points**:

- A gradient is the direction in which the weights should move, computed from a small batch of records.
- The rebuilt images came from very small batches. With large batches it is harder, but nobody gives you a limit that is safe.
- If beginners look confused: "You did not show me your diary, but you told me how your mood changed after each page."
- If experts look bored: "Secure aggregation hides single updates from the server, but the average itself can still leak. It complements differential privacy and does not replace it."

**Transition**: "What would a real promise look like?"

---

## Slide 34: Differential Privacy: The Idea

**Time**: ~1 min
**Talking points**:

- Compare the two curves on the right. Each shows which results are likely. They overlap almost completely, so one result does not tell you which world you are in.
- The promise is about the difference that one participant makes. It says nothing about what the model gets right.
- If beginners look confused: "A survey where everybody sometimes flips a coin and lies. You learn the average, but you cannot hold anybody to an answer."
- If experts look bored: "The same definition works for one patient instead of one hospital. The unit you protect is a decision, and you must state it. The exercise protects a whole client."

**Transition**: ""Nearly the same" needs a number."

---

## Slide 35: Differential Privacy: The Definition

**Time**: ~2 min
**Talking points**:

- Say it in words first: "No result may become much more likely because one participant joined."
- Epsilon is often called the privacy budget. You spend it; you do not earn it. In the exercise delta is 0.00001.
- There is no legal limit for epsilon. It is a choice that you must be able to defend.
- If beginners look confused: "Epsilon zero means that taking part changes nothing at all. Then the model also learns nothing. You always buy some learning with some privacy."
- If experts look bored: "Dwork et al. (2006). The bound holds against any attacker with any side knowledge, and it survives any later processing of the result. No other technique in this module gives that."

**Transition**: "Two steps create this promise. The order matters."

---

## Slide 36: First Clip, Then Add Noise

**Time**: ~2 min
**Talking points**:

- The update is the change a client asks for: its new weights minus the shared weights. The double bars mean the length of that vector.
- Clipping makes the largest possible influence known. Noise of that size can then hide it.
- In the exercise S is 1.0. Clipping happens in every round.
- If beginners look confused: "Everybody may speak, but nobody louder than a fixed limit. Then a little background music is enough to hide who spoke."
- If experts look bored: "This is the Gaussian mechanism. The noise is added to the average and scaled to S, while one client's influence on the average is only its share times S. The share enters the budget on the next slide."

**Transition**: "How much privacy is used up?"

---

## Slide 37: Counting the Privacy Budget

**Time**: ~2 min
**Talking points**:

- Let students point at each letter and say whether it helps or hurts privacy. That is all they must take away.
- Check the example: the square root of 2 times 4 times 11.5 is 9.6, times one quarter and divided by 2 is 1.20. The second part is 4 divided by 16 and by 8, which is 0.03.
- If beginners look confused: "Think of a phone card. Every call costs a bit. The accountant shows the balance."
- If experts look bored: "The formula is the zero-concentrated DP bound: rho = T q squared / (2 sigma squared), epsilon = rho + 2 sqrt(rho ln(1/delta)). The original moments accountant is from Abadi et al. (2016). It protects one client's participation, not one patient."

**Transition**: "What do you pay for a small epsilon?"

---

## Slide 38: Privacy Costs Accuracy

**Time**: ~1 min
**Talking points**:

- Read the curve from left to right. The first bit of noise helps a lot, later noise helps less.
- Ask: "You may not touch the noise. How else can you protect more?" Invite more hospitals, or stop training earlier.
- One run with noise proves nothing. Average several runs, exactly as you would average several measurements.
- If beginners look confused: "Blurring a photo: a little blur hides a face, a lot of blur hides the whole picture."

**Transition**: "You will meet a close relative of this method in deep learning."

---

## Slide 39: A Close Relative: DP-SGD

**Time**: ~1 min
**Talking points**:

- This slide is for those who will train neural networks on personal data. The exercise does not use DP-SGD.
- The two questions in the box are for everybody. An epsilon without its unit is not a claim you can check.
- If experts look bored: "Abadi et al. (2016). Client-level protection for federated learning is in McMahan et al. (2018), Learning Differentially Private Recurrent Language Models. Sampling a random batch amplifies privacy, which is why DP-SGD reaches smaller budgets."

**Transition**: "Back to our hospitals. Privacy in the maths, and permissions in the organisation."

---

## Slide 40: PACT Keeps the Hospitals Apart

**Time**: ~1 min
**Talking points**:

- The averaged weights are SECRET. At SUPERVISED the ceiling is CONFIDENTIAL, so the server would be refused its own weights. That is why it runs at DELEGATING.
- Link back to lesson 10.1: here we have one organisation with departments, not several engines. The consortium agreed on one set of rules.
- If beginners look confused: "Four rooms in one house. Nobody has a key to the neighbour's room."
- If experts look bored: "Design question for the class: when is a consortium one organisation, and when is it several? If the hospitals can overrule the server's rules, you need several engines."

**Transition**: "Now the model goes into service."

---

## Slide 41: Serve the Model, Then Watch It

**Time**: ~1 min
**Talking points**:

- All three engines are known from Module 4. New is only the metric dp_epsilon: privacy becomes a recorded number.
- Score the very model you register. Its noise differs from the runs in the comparison table, so its score differs too.

**Transition**: "How does DriftMonitor decide? A short reminder, because we need it in four lessons today."

---

## Slide 42: Reminder: Two Tests for Drift

**Time**: ~2 min
**Talking points**:

- DriftMonitor flags a column when PSI or the KS test crosses its limit. One flagged column is enough for overall_drift_detected.
- The false-alarm numbers come from 1 minus 0.95 to the power 29, and 1 minus 0.999 to the power 29, if the columns were independent.
- If beginners look confused: "If you roll a die 29 times, you will see a six. That does not make the die unfair."
- If experts look bored: "This is the multiple testing problem from Module 2. The strict threshold plays the role of a Bonferroni correction: 0.05 divided by 29 is 0.0017."

**Transition**: "We trained without sharing records. But what if a table must be shared?"

---

## Slide 43: 10.3 Privacy-Preserving ML

**Time**: ~1 min
**Talking points**:

- Let the class vote: anonymous or not? Most say yes. The next slide shows why the answer is no.
- Differential privacy from lesson 10.2 gives a promise with a number. The methods here are simpler, more common, and weaker. Know both.
- If beginners look confused: "Removing the name tag does not help if only one person in the village is 1.95 metres tall."

**Transition**: "Three kinds of columns hide in every table."

---

## Slide 44: Three Kinds of Columns

**Time**: ~1 min
**Talking points**:

- A quasi-identifier is a column that somebody else also has. A neighbour knows your age and your street. A public register knows your date of birth.
- The attack is a join, the operation you learned in Module 1: match the anonymous table with a public one on the quasi-identifiers.
- If beginners look confused: "One puzzle piece says nothing. Three pieces show the face."
- If experts look bored: "Whether a column is a quasi-identifier depends on what others know, and that grows with time. This is why "anonymous" can expire."

**Transition**: "The answer is to hide each person in a group."

---

## Slide 45: k-Anonymity: Hide in a Group

**Time**: ~2 min
**Talking points**:

- Ask the class for the k of this table before you show the box. Then ask what is lost when the job disappears.
- A group with equal quasi-identifiers is called an equivalence class. The exercise counts them with a group_by, as in Module 1. There the quasi-identifiers are age and gender.
- If beginners look confused: "With k = 6 you are hidden if at least five other people look exactly like you in the table."
- If experts look bored: "Finding the least destructive generalisation is NP-hard in general. Practice uses fixed hierarchies, such as day, month, year of birth. Sweeney (2002)."

**Transition**: "How large should k be?"

---

## Slide 46: Choosing k: Detail or Protection

**Time**: ~1 min
**Talking points**:

- PDPA is Singapore's Personal Data Protection Act. The PDPC is the commission that enforces it. Its k values are guidance, not a fixed legal line.
- The last box links privacy with fairness. Protecting the rare patients by deleting them means the model does not serve them.
- If beginners look confused: "The more people must look like you, the blurrier the description has to be."

**Transition**: "Even a table with a good k can give a secret away."

---

## Slide 47: What k-Anonymity Does Not Hide

**Time**: ~1 min
**Talking points**:

- Give the class half a minute to compare the two teams before you explain.
- Two published tables can also be combined. Each alone may be k-anonymous, and together they single somebody out.
- If beginners look confused: "If everyone in the room has the same secret, knowing the room is enough."
- If experts look bored: "Machanavajjhala et al. (2006) introduced l-diversity; t-closeness then compares distributions. All of them are properties of a table. Differential privacy is a property of a process, which is why it survives combination with other data."

**Transition**: "So far, tables. What about a trained model?"

---

## Slide 48: Membership Inference: Who Was in the Data?

**Time**: ~1 min
**Talking points**:

- The attacker does not need the training data. Asking the model for its probabilities is enough.
- Nobody stole a file here. The model answered a normal question, and the way it answered gave the secret away.
- If beginners look confused: "You recognise your own holiday photos faster than a stranger's. Your speed gives you away."

**Transition**: "How does the attacker learn what "surer" looks like?"

---

## Slide 49: The Shadow Model Attack

**Time**: ~2 min
**Talking points**:

- Three models, and students mix them up: the target (victim), the shadow (practice), and the attack model (the detective).
- In the exercise the target and the shadow are random forests, and the attack model is a logistic regression.
- If beginners look confused: "A burglar buys the same lock and practises at home."
- If experts look bored: "Shokri used many shadow models. Stronger modern attacks compare a row's loss with the loss of models trained with and without that row (Carlini et al., 2022), and report success at a very low false positive rate."

**Transition**: "How do you read the result?"

---

## Slide 50: Reading the Attack Score

**Time**: ~1 min
**Talking points**:

- For an ordinary model you want a high AUC. For an attack on your own model you want 0.5. Students need a moment to turn their thinking around.
- A failed attack does not prove safety. A better attack may exist.
- If beginners look confused: "Here a coin toss is the best news you can get."
- If experts look bored: "For the audit, also report the true positive rate at a false positive rate of 0.1%. It shows whether some people are exposed with certainty."

**Transition**: "What makes a model talk too much?"

---

## Slide 51: Overfitting Is a Privacy Problem

**Time**: ~1 min
**Talking points**:

- In Exercise 10.3 you attack a random forest, then limit its trees (number, depth, rows in each leaf) and attack again. Write down both scores.
- In the exercise the features are random numbers without any link to the label. No version of the model can predict new patients. Say this before they wonder about the poor accuracy.
- If beginners look confused: "A student who learned the answers by heart can recite the old exam. One who understood the subject cannot."
- If experts look bored: "Yeom et al. (2018) show that for a simple loss-based attack, the attacker's advantage is proportional to the generalisation gap. Overfitting is sufficient for leakage, but not necessary."

**Transition**: "Another idea: do not share real rows at all."

---

## Slide 52: Synthetic Data: Artificial Rows

**Time**: ~1 min
**Talking points**:

- Two questions to keep apart: is it useful (similar to the real data), and is it private (not too similar)? They pull in opposite directions.
- Synthetic data cannot contain knowledge that was not in the real data. It is not a way to get more data.
- If beginners look confused: "An artist studies a hundred faces and then draws one that does not exist."

**Transition**: "The exercise uses a classic method for the shape."

---

## Slide 53: The Gaussian Copula

**Time**: ~2 min
**Talking points**:

- A copula is the part of a distribution that describes how columns move together, without the columns' own shapes.
- Ranks make the method robust. One extreme value stays just "the largest" and does not distort the correlation.
- If beginners look confused: "First note who is tall and who is heavy, by rank. Then note that tall people are often heavy. Then invent people who follow both rules."
- If experts look bored: "For general columns, use the empirical quantile function in step 4: x = F-inverse(Phi(z)). A Gaussian copula has no tail dependence, so joint extremes come out too rare. That is a known problem in risk models."

**Transition**: "Are these artificial people safe to publish?"

---

## Slide 54: How Private Is Synthetic Data?

**Time**: ~1 min
**Talking points**:

- A made-up example: a school publishes artificial exam results. The only pupil who took four languages appears in them, unchanged. Which of the three checks would have found this?
- After the exercise, add check 1 yourself. It takes a few lines with NumPy.
- If beginners look confused: "An artist who draws "a face that does not exist" may still have your neighbour in mind."
- If experts look bored: "Privacy metrics on one synthetic table are empirical tests. Only a private training process gives a guarantee, by the post-processing property of differential privacy."

**Transition**: "Last question of this lesson: who may see which result?"

---

## Slide 55: Who May See Which Result?

**Time**: ~2 min
**Talking points**:

- Almost everything is refused. Ask: "Is that a bug?" No. Nobody has written a sharing policy yet, so nothing is shared.
- "What would you add so that the analyst can use the anonymised data?" A knowledge sharing policy from data governance to the ML service, limited to RESTRICTED.
- If beginners look confused: "A new office on the first day: everyone has a key to their own room and to nothing else."
- If experts look bored: "The service administrator heads the unit and would see the prediction through downward visibility. The exercise does not ask for that role."

**Transition**: "The cheapest protection of all comes last."

---

## Slide 56: Data Minimisation

**Time**: ~1 min
**Talking points**:

- Row three is an experiment that students can run: train without the column, compare. If the score hardly moves, drop the column.
- Row four links to the membership attack. Without probabilities the attack becomes harder, though not impossible.
- If beginners look confused: "Travel light. What is not in your bag cannot be stolen."

**Transition**: "The model is trained and the data protected. How do we show this to others?"

---

## Slide 57: 10.4 Model Cards and Compliance Artefacts

**Time**: ~1 min
**Talking points**:

- An artefact is simply a document or file that you can show. "Compliance artefact" means: the paper trail that proves you did the work.
- These documents have one test: can somebody who has never met you use them?
- If beginners look confused: "Medicine comes with a leaflet: what it is for, who must not take it, what can go wrong. Models need one too."

**Transition**: "Four documents, four questions."

---

## Slide 58: Four Documents, Four Questions

**Time**: ~1 min
**Talking points**:

- Customers never meet a model. They meet a system: model, thresholds, extra rules, and the people who handle the result.

**Transition**: "We start with the model card, which you met in Module 3."

---

## Slide 59: The Model Card

**Time**: ~2 min
**Talking points**:

- Read the "out of scope" example slowly. A fraud model that somebody reuses for loans is a classic way to harm people without any bad intent.
- Factors are the groups and conditions for which you report results separately.
- ModelRegistry has no field for a model card. Store the card as a file and log it with the training run.
- If beginners look confused: "It is the leaflet in the medicine box, written for a careful reader and not for an advertisement."
- If experts look bored: "A useful habit: write the limitations before you see the test results. Afterwards one is tempted to explain them away."

**Transition**: "How do you make sure that no section is forgotten?"

---

## Slide 60: A Signature as a Schema

**Time**: ~1 min
**Talking points**:

- A schema is a list of required fields with their types. It turns "please document your model" into something a program can check.
- The example is shortened. The exercise has eleven fields.
- Could a language model write the card? It could draft the text. It must not invent the numbers. Every number comes from a measurement.
- If beginners look confused: "It is an empty form with labelled boxes."

**Transition**: "Now the document one level below: the data."

---

## Slide 61: The Datasheet

**Time**: ~1 min
**Talking points**:

- The exercise fills in the composition section from the data itself: rows, columns, types, missing values. Let the computer write what it can count.
- The other six sections need a person who knows the history. Ask them while they still work here.
- If beginners look confused: "Food has a label: ingredients, origin, best-before date. This is the label for data."

**Transition**: "The third document needs numbers for groups."

---

## Slide 62: Where Bias Comes From

**Time**: ~1 min
**Talking points**:

- Go through the four rows quickly. Module 3 covered them. Today we measure.
- The box at the bottom is the important part. A proxy is a harmless-looking column that carries the same information as the deleted one.
- If beginners look confused: "Taking the word "gender" off the form does not help if the form still asks for the first name."

**Transition**: "The first measure looks only at the decisions."

---

## Slide 63: Demographic Parity: Equal Rates

**Time**: ~1 min
**Talking points**:

- With more than two groups, take the highest rate minus the lowest.
- In the exercise the data has no customer details, so bands of the amount stand in for customer groups. The method is the same for age or gender.
- The limit in the exercise is chosen by the exercise. No law sets this number.
- If beginners look confused: "Two schools admit the same share of applicants. Fair? You cannot say until you know who applied."
- If experts look bored: "Demographic parity is satisfied by a random classifier. It is useful where the base rates themselves are suspect, for example because past policing or past lending shaped the labels."

**Transition**: "The second measure does look at the truth."

---

## Slide 64: Equalised Odds: Equal Errors

**Time**: ~2 min
**Talking points**:

- Two gaps, two kinds of harm. Low recall means that fraud against this group goes unnoticed. A high false positive rate means that honest customers of this group have their cards stopped.
- The code line for the false positive rate reads: take the group, keep the honest rows, average the flags.
- If beginners look confused: "One smoke alarm sleeps through fires. Another screams at toast. Both are bad, in different ways, and people live with both."

**Transition**: "Can we have both kinds of fairness at once?"

---

## Slide 65: You Cannot Have Everything

**Time**: ~1 min
**Talking points**:

- The base rate is how common the event really is in a group. As soon as base rates differ, the measures pull apart.
- This is not a weakness of today's models. No amount of data or computing power removes it.
- If beginners look confused: "You cannot cut a cake so that everyone gets the same size and also exactly what they are hungry for."
- If experts look bored: "In Module 3 you met the same result for credit scoring. New here is the governance consequence: the choice of measure is an artefact with an owner and a date."

**Transition**: "There is a second reason to be careful with these numbers."

---

## Slide 66: Small Numbers Mislead

**Time**: ~1 min
**Talking points**:

- Cover the last column first and ask which clinic has the worse model. Then uncover it.
- Fraud is rare. In the exercise's test data only a handful of fraud cases fall into each of the two lower bands, so look at the counts there too.
- If beginners look confused: "One cloudy day does not make a rainy month."
- If experts look bored: "The Clopper-Pearson interval is exact for counts and works for very small numbers. It returns in lesson 10.5 for certified robustness."

**Transition**: "All this fits into a routine."

---

## Slide 67: The Audit Routine

**Time**: ~1 min
**Talking points**:

- Step 1 comes before step 2 on purpose. Whoever picks the measure after seeing the results can always find one that passes.
- Step 7 is the bridge to lessons 10.6 and 10.7.
- If experts look bored: "Also cross the groups, for example age by gender. Each group alone can look fine while the combination does not. The counts then get small quickly, so the previous slide applies twice."

**Transition**: "The fourth document describes the whole system, and its risk."

---

## Slide 68: EU AI Act: Four Levels of Risk

**Time**: ~2 min
**Talking points**:

- Ask the class to sort: a CV filter (high), a spam filter (minimal), a customer chatbot (transparency), a system that scores citizens for good behaviour (prohibited).
- There are narrow exceptions on every level. For a real product, read the article and ask a lawyer.
- "By choice" is a sentence for the system card. It tells the reader that you know the law and decided to do more.
- If beginners look confused: "Kitchen knife, chainsaw, fireworks, dynamite. Different rules, because different things can go wrong."
- If experts look bored: "Article 6(3) lets a provider argue that an Annex III system poses no significant risk, for example for a narrow preparatory task. A system that profiles people never qualifies."

**Transition**: "In a system card you write this down part by part."

---

## Slide 69: The System Card

**Time**: ~1 min
**Talking points**:

- The mapping from article to document is the seed of the next automation step in lesson 10.6.
- The last box comes back in the capstone. Look for sentences there that describe a plan, not a fact.
- If experts look bored: "Article 11 and Annex IV of the Act list the technical documentation for high-risk systems. A system card covers part of it, not all."

**Transition**: "The documents are written. Then the world changes."

---

## Slide 70: After Release: When Two Tests Disagree

**Time**: ~2 min
**Talking points**:

- DriftMonitor in the locked version cuts the range of the reference data into ten bins of equal width.
- Exercise 10.4 prints both tests for several weeks. Look for a column in which they disagree, plot it, and explain it to your neighbour.
- Small changes on few rows may pass both tests. No alarm does not mean no drift.
- If beginners look confused: "A ruler with one mark per kilometre cannot tell you that a child has grown."
- If experts look bored: "Remedies: take the logarithm of the column before monitoring, or use bins with equal numbers of rows (quantile bins) in your own check."

**Transition**: "We can describe the model, and we can watch it. What if somebody attacks it?"

---

## Slide 71: 10.5 Adversarial Robustness

**Time**: ~1 min
**Talking points**:

- Adversarial means: made by an opponent. Drift is the world changing by accident. An attack is somebody changing the input on purpose.
- This lesson uses scikit-learn and NumPy only. We attack our own model on our own data, which is what a defender does before release.
- If beginners look confused: "You test your own front door by trying to open it without the key."

**Transition**: "Before any attack: what may the attacker do?"

---

## Slide 72: First Question: What Can the Attacker Do?

**Time**: ~1 min
**Talking points**:

- The membership attack in 10.3 and the injection attacks in Module 9 are further kinds. The EU AI Act names data poisoning, model poisoning, adversarial examples and attacks on confidentiality (Article 15).
- Ask: "Which of the two could somebody do to your organisation with a normal customer account?"
- If beginners look confused: "A burglar who has the building plan is more dangerous than one who can only rattle at the door."

**Transition**: "How small may a change be to count as an attack?"

---

## Slide 73: A Budget for Change: Epsilon

**Time**: ~1 min
**Talking points**:

- Say the warning aloud. The two epsilons have nothing to do with each other. The literature uses the same letter for both.
- In two dimensions the square is only a bit larger than the circle. In 29 columns its corners are far away: 5.4 times epsilon.
- The size must fit the data. A change of 0.3 is small for a scaled feature and nothing for an amount in dollars.
- If experts look bored: "The corner distance is the square root of d times epsilon. This is why a certificate in L2 with radius 0.1 says little about an L-infinity attack with epsilon 0.1 in 29 dimensions."

**Transition**: "Which direction hurts the model most? You know the tool from Module 7."

---

## Slide 74: FGSM: One Step Uphill

**Time**: ~2 min
**Talking points**:

- The loss says how wrong the model is. Raising it makes the model more wrong about the true label y.
- Why the sign? The budget limits each column separately, so the best use is to spend all of it in every column.
- If beginners look confused: "Many people lean on a wall. Each one pushes only a little, but all in the worst direction, and the wall moves."
- If experts look bored: "FGSM is the exact maximiser of the linearised loss under an L-infinity budget. For non-linear models it is only a first guess."

**Transition**: "Do it once by hand."

---

## Slide 75: FGSM by Hand

**Time**: ~1 min
**Talking points**:

- Let the class compute row three before you show it.
- Our fraud data has 29 columns. Even weak weights add up over 29 columns.
- If beginners look confused: "One extra gram in every parcel is nothing. In a full lorry it matters."
- If experts look bored: "This linear explanation is the main point of the 2015 paper. It also explains why attacks often transfer from one model to another: similar models have similar weights."

**Transition**: "Our fraud model has no gradient. It is made of trees."

---

## Slide 76: Trees Are Staircases

**Time**: ~1 min
**Talking points**:

- The method is called a finite difference: loss at the upper point minus loss at the lower point, divided by the distance. It needs no access to the inside of the model.
- An everyday example: parking costs 3 dollars for each started hour. Compare the price after 20 minutes and after 80 minutes, and you see how it grows.
- "Whenever you test your own defence, first show that the attack itself works, for example on a very simple model."
- If beginners look confused: "You feel for a staircase in the dark with a big step, not with your toes."
- If experts look bored: "For neural networks, a defence that only hides its gradients is called gradient masking. Athalye et al. (2018) broke several published defences of this kind."

**Transition**: "How do we count the success of an attack?"

---

## Slide 77: Attack Success Rate

**Time**: ~1 min
**Talking points**:

- You used the ASR in Module 9 for jailbreaks. The idea is the same: attempts that worked, divided by attempts that count.
- Report the ASR together with epsilon. "The ASR is 25%" is meaningless without the size of the change.

**Transition**: "One big step is a rough attack. Several small ones are better."

---

## Slide 78: PGD: Many Small Steps

**Time**: ~2 min
**Talking points**:

- The projection is a simple clip here because the budget is a box. Compare it with the original x, not with the previous step.
- The random start avoids getting stuck at a flat spot.
- If beginners look confused: "Walk uphill in small steps, on a leash that is tied to the starting point."
- If experts look bored: "Madry et al. (2018) treat PGD as the standard first-order attack. On a tree model the extra steps may add little, and can even lose against FGSM. The exercise prints the difference. Look at the sign."

**Transition**: "Now the defence."

---

## Slide 79: Adversarial Training

**Time**: ~2 min
**Talking points**:

- Read the formula from the inside out: the attacker maximises, the trainer minimises. It is a game between two players.
- Attack the new model with fresh examples made against the new model. Replaying the old examples is too easy a test.
- Compare clean accuracy as well. A robust model that catches less fraud may be the worse choice.
- If beginners look confused: "Vaccination: a weak version of the illness teaches the body. It protects against this illness, not against all of them."
- If experts look bored: "The exercise takes one round of FGSM examples from the baseline model, a cheap approximation of the min-max problem. Tsipras et al. (2019) discuss why robustness and accuracy can be at odds."

**Transition**: "The second kind of attack comes much earlier."

---

## Slide 80: Data Poisoning

**Time**: ~2 min
**Talking points**:

- The exercise flags the 10% most suspicious of 2,000 rows. If all bad rows were among them, precision would be about one half, because only about 5% of the rows are bad.
- A suspicious row is not a guilty row. It can be a rare but true case. That is why a person looks at it.
- If beginners look confused: "Proof-reading a dictionary: you do not check every word, you check the ones that look strange."
- If experts look bored: "The score is a simple stand-in for influence functions (Koh and Liang, 2017), which estimate how the test loss would change without the row. A further trap: the model was trained on the bad labels and has partly learned them. Scoring rows with a model that did not see them works better."

**Transition**: "Adversarial training helped, but nobody can promise that the next attack fails. Can we get a promise?"

---

## Slide 81: Randomised Smoothing: Let Many Copies Vote

**Time**: ~1 min
**Talking points**:

- Each copy gets its own random change, drawn from a normal curve with spread sigma.
- A vote of 190 to 10 is hard to turn. A vote of 101 to 99 is not. So the size of the majority decides how strong the promise is.
- If beginners look confused: "Ask one person and a small trick may fool them. Ask two hundred people standing at slightly different places."

**Transition**: "From the vote we can compute a safe distance."

---

## Slide 82: The Certified Radius

**Time**: ~2 min
**Talking points**:

- Whoever wants to use the certificate has to deploy the voting, with all its model calls. Plan for the time it takes.
- The exercise therefore counts a certificate only when the vote is also correct.
- More noise allows a larger radius, but too much noise hides the signal and the vote gets worse. Watch both columns.
- If beginners look confused: "The promise is a fence around one point: inside the fence, the answer cannot change."
- If experts look bored: "Cohen, Rosenfeld and Kolter (2019). The bound is tight for Gaussian noise. It follows from the Neyman-Pearson lemma, which you met in Module 2."

**Transition**: "Why "a safe lower estimate" and not simply the share of votes?"

---

## Slide 83: Why a Lower Bound?

**Time**: ~1 min
**Talking points**:

- Without the lower bound, 200 of 200 would give an infinite radius. That is obviously wrong, and it shows why the bound is needed.
- The 95% holds for each row separately. If you certify many rows, a few certificates will be wrong.
- If beginners look confused: "You tossed a coin three times and got heads each time. You would not bet your house that it always shows heads."
- If experts look bored: "The exact ceiling is sigma times norm.ppf(0.05 to the power 1/n). Cohen et al. used 100,000 samples and alpha 0.001."

**Transition**: "Put the defences side by side."

---

## Slide 84: Tested or Guaranteed?

**Time**: ~1 min
**Talking points**:

- This table is the lesson in one picture. Row three is what people get wrong in reports.
- A test can show that a model is weak. It can never show that a model is strong against everything.

**Transition**: "Numbers alone do not find every weakness. People do."

---

## Slide 85: Red Teaming the Whole System

**Time**: ~1 min
**Talking points**:

- A red team plays the opponent, with permission. Module 9 did this for language models. Here the target is the whole system: model, rules, people and data flow.
- "Off limits" is part of the scope. Agree in writing what the team may touch, before it starts.
- Step 5 is where most teams stop too early. A finding without a repeated test is not closed.

**Transition**: "We now have many checks. Who makes sure that they all run?"

---

## Slide 86: 10.6 Compliance Automation with PACT

**Time**: ~1 min
**Talking points**:

- To comply means to do what a rule asks. Compliance automation means that a program checks regularly whether we still do it.
- We teach how to build such a check, not law. For a real product, a lawyer reads the original text.
- If beginners look confused: "A pilot's checklist: the pilot knows how to fly, and the list makes sure that nothing is forgotten."

**Transition**: "First, what do the rules want?"

---

## Slide 87: EU AI Act: What High-Risk Systems Must Do

**Time**: ~2 min
**Talking points**:

- Match the rows with today's lessons: Article 10 is the bias audit of 10.4, Article 12 the audit trail of 10.1, Article 15 the attacks of 10.5.
- For small companies the lower of the two amounts applies, not the higher.
- These duties do not apply yet. A system that you design now will probably still run in December 2027, so build for them today.
- If beginners look confused: "Read only the right-hand column. It is a list of good habits that became law."
- If experts look bored: "Article 26 adds duties for those who use a high-risk system, for example keeping its logs for at least six months. Article 27 asks some of them, such as banks that score credit, for a fundamental rights impact assessment before first use."

**Transition**: "Large language models have their own set of duties."

---

## Slide 88: General-Purpose Models Have Own Duties

**Time**: ~1 min
**Talking points**:

- A general-purpose model can do many different tasks. Large language models are the usual example. The provider is whoever brings the model to market, not everybody who uses it.
- These duties concern the model. The risk levels of the last lesson concern the use. A company can be under both.
- Free and open-source models are exempt from the first two rows, unless they have systemic risk.
- If experts look bored: "Articles 53 and 55. Providers can follow the voluntary Code of Practice to show that they comply. Whether a strong fine-tune makes you a provider is a real question for students of Module 9. Commission guidelines address it."

**Transition**: "How does Singapore do it?"

---

## Slide 89: Singapore: One Law, Several Guides

**Time**: ~2 min
**Talking points**:

- PDPA covers personal data in every kind of software, not only in AI. IMDA is the media and technology authority, and AI Verify comes from there.
- The three days start when the organisation has assessed that the breach must be notified. A breach must be notified if significant harm is likely, or if 500 or more people are affected.
- The framework for agents has four parts: limit the risks at the start, keep people accountable, use technical controls, and help end users act responsibly. PACT envelopes belong to the third part.
- If beginners look confused: "One rule book that you must follow, and several good recipe books."
- If experts look bored: "The 10% cap applies to organisations with a yearly turnover in Singapore above SGD 10 million, since 1 October 2022."

**Transition**: "For banks and insurers there is more."

---

## Slide 90: Finance: What MAS Expects

**Time**: ~1 min
**Talking points**:

- Guidelines state what the supervisor expects. They are not a law with fines attached, but a bank that ignores them will have to explain itself.
- "How much each one matters" is called risk materiality. It looks at impact, complexity and how much people rely on the AI.
- The document names AI agents, drift, fairness assessments, incidents and retirement. It reads like the table of contents of this module.
- If experts look bored: "Part one is sections 3 and 4, on oversight and on key systems, policies and procedures. Part two is sections 5 and 6, on life cycle controls and on capability and capacity."

**Transition**: "And there is a worldwide standard."

---

## Slide 91: ISO/IEC 42001: Managing AI as an Organisation

**Time**: ~1 min
**Talking points**:

- Published in December 2023. Companies know the pattern from ISO/IEC 27001 for information security: say what you do, do it, check it, improve it.
- When a supplier shows this certificate, ask which part of the company it covers, and then still ask for the model card.
- If beginners look confused: "A kitchen with a hygiene certificate is run well. You still taste the soup."

**Transition**: "Three kinds of rules. Keep them apart."

---

## Slide 92: Law, Expectation, Standard

**Time**: ~1 min
**Talking points**:

- In a compliance report, state for each check which of the three kinds it belongs to. Mixing them is a common reason for wrong alarm, or for wrong calm.
- Position checked on 24 December 2026. Sources: the Commission's AI Act Service Desk, PDPC, IMDA and MAS websites.
- If experts look bored: "Territorial scope is Article 2(1) of the Act."

**Transition**: "Now we build. From a sentence to true or false."

---

## Slide 93: From a Duty to a Check

**Time**: ~2 min
**Talking points**:

- Do another one together: Article 12, automatic logs. What would we see? A log file, recent entries, a rule for how long they are kept. Then turn it into facts.
- Step 2 is the hard part, and it needs a person who understands the text. Steps 3 and 4 are easy.
- If beginners look confused: ""Drive carefully" cannot be checked. "Speed below 50 and lights on" can. But it is not the whole of careful driving."
- If experts look bored: "A rule is a predicate over artefacts. A check like this is sound only if passing it is necessary for compliance. It is never sufficient, so report failures with confidence and passes with caution."

**Transition**: "The audit applies these rules one by one."

---

## Slide 94: The Audit Function

**Time**: ~2 min
**Talking points**:

- The rules are data and the function is code. When the law changes, you edit the table, not the function. Remember the opening case: the dates moved.
- No language model runs here. The same facts always give the same answer, and you can explain every line to an auditor.
- In the exercise, the four sets of rules are also written as Signatures, which serve as schemas again. A comment there says what each set is: the PDPA and the EU AI Act are laws, the MAS TRM Guidelines are supervisory guidance, and AI Verify is voluntary. The articles used are the duties for high-risk systems. For uses such as credit scoring they apply from 2 December 2027.
- If beginners look confused: "The function goes through a shopping list and writes down what is not in the basket."
- If experts look bored: "Ask the class where a language model could still help: reading documents to propose facts. A person then confirms them, and the rule engine decides."

**Transition**: "There is a weak spot. Look at the word "facts"."

---

## Slide 95: A Tick Is Not Evidence

**Time**: ~2 min
**Talking points**:

- The exercise uses plain True and False so that you can see the logic. In the capstone, every compliance line that passes rests on a measurement or on a test that ran.
- Pick one line of the table and let the class write the two lines of Python that would read it.
- If beginners look confused: "A signed attendance list proves more than the sentence "everybody was there"."

**Transition**: "Facts also grow old. How do we notice?"

---

## Slide 96: When the Data Drifts, Audit Again

**Time**: ~2 min
**Talking points**:

- This is called continuous compliance: not one inspection a year, but a check whenever the ground moves.
- In Exercise 10.6 the signal comes from DriftMonitor. It does not start the audit. Your code reads overall_drift_detected and calls the audit function.
- The chain ends at a person on purpose. The program finds the gap and must not close it by itself.
- If beginners look confused: "After a renovation, the fire inspector comes again."
- If experts look bored: "DriftMonitor.schedule_monitoring takes a DriftSpec with an on_drift_detected callback. It runs only as long as the Python process does, so production needs a proper scheduler around it."

**Transition**: "Other teams want to use this check too."

---

## Slide 97: The Check as a Service

**Time**: ~1 min
**Talking points**:

- Follow one request through the code: the name comes in, the facts are read, the audit runs, the report goes out.
- The exercise has no register yet, that comes in lesson 10.7. It works with one example pipeline and does not start the server. It calls the function directly.
- The audit agent is governed as well. Its envelope allows run_audit and generate_report, and blocks modify_model and delete_audit_log. The inspector must not be able to change what is inspected.

**Transition**: "Before we go on, a warning about the whole idea."

---

## Slide 98: What Automation Cannot Do

**Time**: ~1 min
**Talking points**:

- Say it plainly: a green dashboard is a reason to look closer from time to time, not a reason to stop looking.
- Countermeasure: every month, take one PASS at random and ask for its evidence.
- If experts look bored: "Sampling a few passes gives you an estimate of the false-pass rate. That number belongs in the report to the board."

**Transition**: "One model is under control. Now imagine two hundred."

---

## Slide 99: 10.7 Enterprise ML Governance

**Time**: ~1 min
**Talking points**:

- Ask the question from the slide to anyone who works in a company. The usual answer is a spreadsheet, and it is out of date.
- MAS expects financial institutions to keep an inventory of their AI. This lesson builds one.
- If beginners look confused: "A library with two hundred books needs a catalogue. A shelf with three does not."

**Transition**: "Start with the catalogue."

---

## Slide 100: A Register for Every Model

**Time**: ~1 min
**Talking points**:

- ModelRegistry from Module 3 keeps the model file, its scores and its stage. This register keeps the governance facts beside it. You need both.
- The exercise hashes a made-up text to keep things short. A real register hashes the training files. The capstone does that.
- If beginners look confused: "The catalogue card of a library book: title, edition, shelf, and whether it is on loan."
- If experts look bored: "One column is still missing in the exercise: a named owner. Ask students to add it. Without an owner, no alert has an address."

**Transition**: "In code, a table is a class."

---

## Slide 101: The Register in DataFlow

**Time**: ~1 min
**Talking points**:

- You used @db.model and db.express in Module 3. New is only what we store.
- A second table, GovernanceEvent, stores what happened: type, model, who, details, time. The first table is the state, the second is the history. You need both for an investigation.
- A practical trap: do not switch on postponed annotations (a future import) in this file. DataFlow needs the real types.

**Transition**: "With all models in one table, rules can be applied to all of them."

---

## Slide 102: Blocking or Warning?

**Time**: ~2 min
**Talking points**:

- Quick check: a model has no owner, and its telephone list is old. Verdict? BLOCKED, because of the owner.
- Exercise 10.7 has five policies of its own. Before you run it, write beside each one the severity that you would choose, then compare.
- If everything blocks, people find ways around the system. If nothing blocks, it is decoration.
- If beginners look confused: "A red traffic light and a petrol warning lamp. Both matter, but only one makes you stop at once."
- If experts look bored: "Policies as data again: id, name, test, severity. Store the version of the policy set with each verdict, so that you can explain an old approval by the rules of that day."

**Transition**: "Sometimes the right decision is to say goodbye to a model."

---

## Slide 103: How Many Alerts Before You Act?

**Time**: ~1 min
**Talking points**:

- Ask two groups to choose a row: one runs a film recommender, the other a model that sets the dose of a medicine.
- For a high-risk model you might act on the first alert, and let a person confirm it within hours.
- If beginners look confused: "One sneeze is dust. Sneezing all week is a cold."
- If experts look bored: "This is a run rule from statistical process control. The alternative is a cumulative statistic, which reacts to small but lasting shifts."

**Transition**: "What does retiring a model involve?"

---

## Slide 104: Retiring a Model, Step by Step

**Time**: ~2 min
**Talking points**:

- RETIRING and RETIRED are two states on purpose. In between, other systems move away from the model.
- Step 4 is the red thread again. "Access was removed" is a claim. Reading the clearance back is the evidence.
- MAS names the points to plan for: dependencies, how long data is kept, secure removal from production, and telling those concerned.
- If beginners look confused: "When a colleague leaves, you collect the keys, update the phone list and hand over the work, in that order of urgency."
- If experts look bored: "PACT also refuses if you ask for the weights directly: they are above RESTRICTED. The policy engine and PACT are two independent barriers."

**Transition**: "In code, limiting is one call."

---

## Slide 105: Lowering a Clearance in Code

**Time**: ~1 min
**Talking points**:

- Contexts are frozen snapshots. That protects against an agent that changes its own rights, and it also means that a snapshot can be out of date.
- verify_action and check_access always ask the engine, so they see the new clearance at once.
- If beginners look confused: "You changed the lock, but somebody may still have an old list of who is allowed in."

**Transition**: "Next problem: one platform, several customers."

---

## Slide 106: Many Customers on One Platform

**Time**: ~2 min
**Talking points**:

- This is called multi-tenancy: several customers, the tenants, in one building.
- Exercise 10.7 does it with two banks. It looks up the role by its name, so role names must differ between the banks. A login is the stronger solution, and in Kailash that is the job of Nexus.
- Test it from the outside: log in as one clinic and ask for an item of the other. The answer must be no.
- If beginners look confused: "In a block of flats, your key opens your own door and the front door, and nothing else."
- If experts look bored: "Separate engines give separate rules and separate audit files. The data stores, caches and model files need the same separation, or the leak moves there."

**Transition**: "Finally, the day on which something goes wrong."

---

## Slide 107: An Incident: Some Wait Longer

**Time**: ~2 min
**Talking points**:

- Hide the right-hand box and let the class guess the cause first.
- Exercise 10.7 has an incident of its own, with payments. Use the same method there: measure step by step, for each group, before and after.
- Customers meet the whole chain. An audit that looks at one box only can miss the fault.
- If beginners look confused: "The soup is salty. Taste after each cook, and you know who did it."
- If experts look bored: "Replacing one component by its old version and measuring again is called an ablation. It works for prompts, filters and thresholds in language model systems as well."

**Transition**: "What do you do, and in which order?"

---

## Slide 108: Incident Response

**Time**: ~1 min
**Talking points**:

- First stop the harm, then look for the cause. Engineers like to start with step 3.
- Decide before the incident who may switch a model off at night. If that person is on holiday, who else?
- The three days run from the assessment that the breach must be notified. The EU deadlines are in Article 73: 10 days for a death, 2 days for a widespread infringement or serious disruption of critical infrastructure.
- If beginners look confused: "Fire: first get people out, then call for help, and look for the cause last."

**Transition**: "How far along is your own organisation?"

---

## Slide 109: How Mature Is Your Governance?

**Time**: ~1 min
**Talking points**:

- This scale is a teaching aid, not an official standard. Ask each student to place their own organisation, silently.
- "What is the smallest step to the next level?" For most it is the register: a list of all models with an owner.
- If beginners look confused: "You do not climb five stairs at once."

**Transition**: "All parts are ready. Time to put them together."

---

## Slide 110: 10.8 Advanced Capstone

**Time**: ~2 min
**Talking points**:

- This is the capstone of the Advanced Certificate and of the whole programme. Six tasks, all from lessons you have now seen.
- An attestation is a statement that somebody signs: "this is what the system is, and this is what we checked". Ours is a practice document.
- The surprise is planned: the first model, with all the privacy noise, turns out to be unusable. What you do then is the real exercise.
- If beginners look confused: "Nothing new is needed. It is a jigsaw puzzle, and you have made all the pieces."

**Transition**: "How do the parts sit on top of each other?"

---

## Slide 111: The Complete System

**Time**: ~1 min
**Talking points**:

- Read from the bottom up. Each layer supplies evidence to the top one.
- Point to layer 2 and ask why it is not deployed. The next slide answers it.

**Transition**: "The privacy budget decides."

---

## Slide 112: When the Privacy Budget Explodes

**Time**: ~2 min
**Talking points**:

- The numbers come from the exercise's function prediction_epsilon: one bank can shift the average of three clipped rows by at most the square root of 2, divided by 3.
- The noise also hides most of the fraud signal. So the design fails twice: no privacy, and poor accuracy.
- The team therefore deploys another model, trained on the pooled data of all banks and without differential privacy. That is allowed in this simulation. Ask what it means for the documents.
- If beginners look confused: "One blurred photo hides you. Average a thousand blurred photos and the face comes back."
- If experts look bored: "rho = n times (2/9) / 2, epsilon = rho + 2 sqrt(rho ln(1/delta)). To answer many queries privately, train a student model on a limited number of noisy labels. PATE (Papernot et al., 2017) does that."

**Transition**: "So which model do our documents describe?"

---

## Slide 113: Describe the Model That Runs

**Time**: ~1 min
**Talking points**:

- Nobody writes the misleading sentence on purpose. It was true when it was written, and then the project moved on.
- A practical habit: put the version number into every sentence that makes a claim. The capstone has several models, so go through your attestation line by line and ask "which one?"
- If beginners look confused: "You test-drove the electric car and bought the diesel. Do not put the electric sticker on it."

**Transition**: "One more order that matters: check first, then go live."

---

## Slide 114: Check First, Then Promote

**Time**: ~2 min
**Talking points**:

- A new version always starts in staging, where nobody depends on it. That is the safe place to check.
- The training data hash goes into the policy check as well. Hash the data that was really used, including the added FGSM rows.
- If beginners look confused: "Taste the soup before it leaves the kitchen."
- If experts look bored: "Between staging and production there is also the stage shadow: the model answers real requests, but nobody acts on its answers. For a real launch, use it."

**Transition**: "In service, every request passes PACT first."

---

## Slide 115: Ask PACT, Then Score

**Time**: ~1 min
**Talking points**:

- Compare the condition: only auto_approved passes. Flagged, held and blocked all stop here. That is fail-closed.
- features_of stands for the few lines that build the feature dictionary.
- The server is not started in the exercise. The function is called directly, and the attestation says so.

**Transition**: "A last look at the numbers before we sign."

---

## Slide 116: The Trap of High Accuracy

**Time**: ~1 min
**Talking points**:

- You met this in Module 3 under class imbalance. It returns here because an attestation is read by people who will not ask how rare the event is.
- Print the share of rare cases in your own data first, then judge the accuracy.
- If beginners look confused: "A smoke alarm without a battery is right on every day without a fire."

**Transition**: "Now the attestation itself."

---

## Slide 117: Anatomy of an Attestation

**Time**: ~2 min
**Talking points**:

- Each compliance line is built by a small function: COMPLIANT only if the evidence is there, otherwise NON_COMPLIANT.
- The audit trail counts as evidence only if it is intact and has more than zero entries. You saw why in lesson 10.1.
- If beginners look confused: "A good reference letter: who, what, when, and how I know it."
- If experts look bored: "No line in the exercise passes because somebody typed True. For Article 9, PACT must refuse one forbidden action and the drift monitor must have stored a check. Ask how far such a small test reaches, and which second test would make the line stronger."

**Transition**: "And what is the overall verdict?"

---

## Slide 118: Writing Down a Gap

**Time**: ~2 min
**Talking points**:

- Look for the open lines in the output of your own capstone. Then fill in this table for each of them.
- "Would you rather tell your manager about the gap, or have the regulator find it?"
- The last column is the one that management needs in order to decide: wait, or start with limits.
- If beginners look confused: "A good workshop tells you which part is worn, what it costs and how long you can still drive."
- If experts look bored: "A list of open gaps with owners and dates is itself a control. Risk management is about known and accepted risk, not about zero risk."

**Transition**: "This is how your work is assessed."

---

## Slide 119: How the Capstone Is Assessed

**Time**: ~1 min
**Talking points**:

- There are no percentages. Each dimension is met or not met, just like a requirement in the attestation.
- Observability is the one that students forget. If the grader has to guess, it is not met.
- Framework discipline: this module uses scikit-learn for the simple classifier. That gap is documented, so it is fine here.

**Transition**: "Let us get you ready for the lab."

---

## Slide 120: Lab Setup

**Time**: ~1 min
**Talking points**:

- Every exercise also exists as a notebook, for your computer and for Colab.
- Read the task list at the top of the file first. Then predict the output before you run a cell.
- When a check refuses more than you expect, look at the posture first.
- If beginners look confused: "You have seen each step on a slide today. Keep the deck open beside the code."

**Transition**: "One table to keep beside your editor."

---

## Slide 121: The Kailash Calls of This Module

**Time**: ~1 min
**Talking points**:

- Do not read the table aloud. Tell students to photograph it.
- 10.5 is missing on purpose. It uses scikit-learn and NumPy only, so that you see every step of an attack.

**Transition**: "Before the lab, three cases to argue about."

---

## Slide 122: Discussion 1: Pooled Data

**Time**: ~2 min
**Talking points**:

- Give pairs two minutes, then collect two opposite answers.
- There is no single right answer. A good one names the unit of protection, a number, and somebody who decides.
- If experts look bored: "Push further: with only three banks, client-level privacy is expensive. Protecting single customers inside each bank may be cheaper and closer to what the law cares about."

**Transition**: "Second case: a night shift."

---

## Slide 123: Discussion 2: The Alarm at 3 a.m.

**Time**: ~2 min
**Talking points**:

- A runbook is a written list of steps for the person on duty, who may be new and tired.
- Let one group play the person on duty and another the manager who is woken up. What does the manager want to know first?
- Often the cause is dull: a column in cents instead of dollars. Check the data feed before you doubt the model.

**Transition**: "Third case: a signature."

---

## Slide 124: Discussion 3: Would You Sign?

**Time**: ~2 min
**Talking points**:

- Show the first box, let them write for two minutes, and only then show the answer.
- The second version is longer and sounds weaker. It is the one that survives a question from an expert.
- Ask who would trust which version more. Most customers prefer the second.
- If experts look bored: "Point out what even this version hides: only three groups, only one attack, no interval on the 4%."

**Transition**: "Let us collect what you take home."

---

## Slide 125: Before You Go Live

**Time**: ~1 min
**Talking points**:

- Use this list for your own project next week. Each row has one question that a colleague can ask you.
- If a row is open, write it down. An open row with an owner is much better than a tick without evidence.

**Transition**: "The same content at three levels."

---

## Slide 126: What to Take Home

**Time**: ~2 min
**Talking points**:

- Ask three volunteers to explain one line each, one from every column, in a single sentence.
- If a student can explain only the left column, the module was still a success.

**Transition**: "And the tools, all in one picture."

---

## Slide 127: Kailash Platform: Complete Map

**Time**: ~1 min
**Talking points**:

- Seven packages. One sentence each: workflows, database, machine learning, language model tuning, agents, governance, web service.
- The packages do not make a system safe by themselves. They give you checks and records. You decide where to use them.

**Transition**: "You know these engines one by one."

---

## Slide 128: The 13 ML Engines: Where You Met Them

**Time**: ~1 min
**Talking points**:

- A reference for later. Students can tick off the ones they could use without help.
- In Module 10 you used three of them: ModelRegistry, InferenceServer and DriftMonitor.

**Transition**: "One idea has run through all ten modules."

---

## Slide 129: The Feature Engineering Spectrum

**Time**: ~1 min
**Talking points**:

- USML stands for unsupervised machine learning, FE for feature engineering.
- The first five stages make the model stronger. The last one makes it accountable. That is why it comes at the end, and why you cannot skip it.
- If beginners look confused: "First you chose the ingredients yourself, then the machine chose them. Now you decide what may go on the table at all."

**Transition**: "Look at how far you have come."

---

## Slide 130: The Journey: Ten Modules

**Time**: ~1 min
**Talking points**:

- Give the class half a minute to read the table in silence. Then ask: "Which module changed how you work?"
- Module 1 began with loading a file. Module 10 ends with a document that you can defend.

**Transition**: "What do you get for it?"

---

## Slide 131: Your Certificates

**Time**: ~1 min
**Talking points**:

- The Foundation Certificate is required before the Advanced one.
- Quizzes need 70% each. The average does not help: a very good quiz cannot make up for a weak one.
- Check today what is still open for you. Most often it is an exercise that was started and never run to the end.

**Transition**: "A word about the quiz."

---

## Slide 132: Assessment Preview

**Time**: ~1 min
**Talking points**:

- Offer a fixed hour for questions before the quiz.
- Ask each student to name the one lesson that they will repeat first.

**Transition**: "And after the quiz?"

---

## Slide 133: Where You Go From Here

**Time**: ~1 min
**Talking points**:

- This is the last module, so there is no preview of a next one. The next step is your own work.
- The right-hand column can be done in one week without any new software. Ask each student to choose one item now and to write it down.

**Transition**: "One last thought."

---

## Slide 134: The Final Question

**Time**: ~1 min
**Talking points**:

- Read the question slowly, then wait. Ask one or two students for their answer in one sentence.
- A good answer mentions a person, a limit and a proof.

**Transition**: "Thank you, and congratulations."

---

## Slide 135: Module 10 Complete

**Time**: ~1 min
**Talking points**:

- Congratulate the class. They have finished the programme.
- Keep the remaining time for questions. The best ones often come now.

---
