# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""ASCENT Module 10 — AI-Resilient Assessment Questions

AI Governance, Safety & Enterprise
Covers: Multi-organisation governance, federated learning with differential
        privacy, privacy-preserving ML, compliance artefacts, adversarial
        robustness, compliance automation, enterprise governance, regulated AI
        capstone
"""

QUIZ = {
    "module": "ASCENT10",
    "title": "AI Governance, Safety & Enterprise",
    "questions": [
        # ── Lesson 1: Multi-organisation governance ──────────────────────────
        {
            "id": "10.1.1",
            "lesson": "10.1",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "A bank and a regulator use the function below to decide on access. An "
                "inspector with CONFIDENTIAL clearance asks for a PUBLIC report and is "
                "refused. Why?"
            ),
            "code": (
                "if clearance.value < item.classification.value:\n"
                '    return {"allowed": False, "reason": "clearance too low"}'
            ),
            "options": [
                (
                    "A) A higher clearance than needed is not allowed. It must match the item "
                    "exactly."
                ),
                "B) PUBLIC items have no classification, so the comparison always fails.",
                "C) The comparison must use > instead of <.",
                "D) .value is text, and text is compared in alphabetical order.",
            ],
            "answer": "D",
            "explanation": (
                'Text is compared letter by letter, and "c" comes before "p". So '
                '"confidential" < "public" is True. The ConfidentialityLevel values '
                "themselves have the right order: PUBLIC, RESTRICTED, CONFIDENTIAL, SECRET, "
                "TOP_SECRET. Test access rules with more than one combination of levels, "
                "because some wrong rules give the right answer by luck."
            ),
            "learning_outcome": "Compare clearance levels correctly",
        },
        {
            "id": "10.1.2",
            "lesson": "10.1",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "In Exercise 1 the bridge between bank and regulator permits the "
                "compartments model_cards and audit_trails. It restricts customer_data. The "
                "lead inspector has SECRET clearance and works at the DELEGATING posture. "
                "The loan records are SECRET and belong to customer_data. What happens when "
                "she asks for them?"
            ),
            "options": [
                "A) She gets them, because SECRET clearance covers SECRET items.",
                "B) She is refused, because DELEGATING stops at CONFIDENTIAL.",
                "C) She is refused, because the bridge restricts the data.",
                "D) She gets them, but without the names of the customers.",
            ],
            "answer": "C",
            "explanation": (
                "Two checks must both pass. Her clearance is high enough: DELEGATING allows "
                "items up to SECRET. But the bridge says which kinds of data may cross "
                "between the two organisations, and customer data may not. She does get the "
                "audit log, which is also SECRET, because audit_trails is permitted."
            ),
            "learning_outcome": "Combine clearance with the rules of a bridge between organisations",
        },
        {
            "id": "10.1.3",
            "lesson": "10.1",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "After the simulated inspection, the audit trail of the bank shows the "
                "action checks of its own agents. The refused requests of the regulator are "
                "missing. They were decided by your own function check_cross_org_access. "
                "What follows?"
            ),
            "options": [
                "A) The requests were not refused, otherwise the engine would show them.",
                "B) Your function must write its own records.",
                "C) The integrity check must be run a second time to load them.",
                "D) Refused requests are never recorded, because nothing happened.",
            ],
            "answer": "B",
            "explanation": (
                "The engine knows only what it is asked. Code around it that takes "
                "decisions must record them itself. For an investigation, refused requests "
                'are often the most interesting ones. Before you promise a "complete audit '
                'trail", list every place in which access is decided.'
            ),
            "learning_outcome": "Find gaps in an audit trail",
        },
        # ── Lesson 2: Federated learning and differential privacy ────────────
        {
            "id": "10.2.1",
            "lesson": "10.2",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "Three hospitals train the same model. Hospital A has 8,000 patients, B and "
                "C have 1,000 each. After one round, a weight is 1.0 at A, 2.0 at B and 4.0 "
                "at C. What does FedAvg compute?"
            ),
            "options": [
                "A) 1.4",
                "B) 2.33",
                "C) 7.0",
                "D) 1.0",
            ],
            "answer": "A",
            "explanation": (
                "FedAvg weights each hospital by its number of rows: (8,000 x 1.0 + 1,000 x "
                "2.0 + 1,000 x 4.0) / 10,000 = 1.4. The plain average is 2.33. It would "
                "give a patient at a small hospital eight times as much influence as a "
                "patient at the large one. The next round starts at every hospital from the "
                "new common value."
            ),
            "learning_outcome": "Compute a FedAvg update",
        },
        {
            "id": "10.2.2",
            "lesson": "10.2",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "A student adds differential privacy to federated training. Why does the "
                "code below not give the promised protection?"
            ),
            "code": (
                "noisy = update + rng.normal(0, sigma * clip_norm, update.shape)\n"
                "norm = np.linalg.norm(noisy)\n"
                "private = noisy * min(1.0, clip_norm / norm)"
            ),
            "options": [
                "A) The noise must be the same for all clients, so that it cancels out.",
                "B) Clipping is not needed, because noise alone hides every client.",
                "C) The noise is added before the clipping. Clip first.",
                "D) The noise must be added to the raw patient data instead.",
            ],
            "answer": "C",
            "explanation": (
                "Clipping limits how much one client can change the result. The noise is "
                "chosen to hide exactly this largest change. In the wrong order, the "
                "clipping also cuts the noise, and the calculation of epsilon no longer "
                "holds. The code still runs and may even give a better accuracy, so nobody "
                "notices."
            ),
            "learning_outcome": "Apply clipping and noise in the right order",
        },
        {
            "id": "10.2.3",
            "lesson": "10.2",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "The privacy budget for your settings:\n"
                "\n"
                "  3 rounds:  sigma 1 = 2.94   sigma 2 = 1.43   sigma 3 = 0.94\n"
                "  5 rounds:  sigma 1 = 3.85   sigma 2 = 1.86   sigma 3 = 1.22\n"
                "\n"
                "Your limit is epsilon 1.5. You train 3 rounds with sigma 2, and want 5 "
                "rounds. What do you do?"
            ),
            "options": [
                "A) Keep sigma 2, because epsilon does not depend on the number of rounds.",
                (
                    "B) Raise sigma to 3, which gives 1.22, and check how much accuracy it "
                    "costs."
                ),
                "C) Lower sigma to 1, because more rounds need less noise.",
                "D) Keep sigma 2 and report the value for 3 rounds.",
            ],
            "answer": "B",
            "explanation": (
                "Every round reveals a little more, so the budget grows with the number of "
                "rounds. A lower epsilon means stronger protection. More noise lowers "
                "epsilon and usually costs accuracy. Five noisier rounds may even be worse "
                "than three, so measure both."
            ),
            "learning_outcome": "Balance rounds, noise and privacy budget",
        },
        {
            "id": "10.2.4",
            "lesson": "10.2",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                'A hospital says: "Our patient data never leaves the building. Only model '
                'weights do. So we need no further protection." What do you answer?'
            ),
            "options": [
                "A) That is right, because weights are only numbers.",
                "B) The weights must be sent on paper, so that nobody can read them.",
                "C) Federated learning is forbidden for patient data.",
                "D) Weights can still reveal something about single patients.",
            ],
            "answer": "D",
            "explanation": (
                "Federated learning keeps the raw data in place, which lowers the risk. But "
                "weights are computed from the data. If a model is trained on few patients, "
                "an attacker can find out whether a certain person was among them. "
                "Differential privacy limits what one participant can reveal."
            ),
            "learning_outcome": "Explain what federated learning protects and what it does not",
        },
        # ── Lesson 3: Privacy-preserving ML ──────────────────────────────────
        {
            "id": "10.3.1",
            "lesson": "10.3",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "You replace exact ages by age bands and count the patients in each group: "
                "12, 7, 3 and 5. Your rule is k = 5. What must you do?"
            ),
            "options": [
                "A) Merge the group of 3 with another group, or leave its rows out.",
                "B) Nothing, because the average group has more than 5 patients.",
                "C) Leave out the group of 5 as well, because it must be larger than 5.",
                "D) Add two invented patients to the group of 3.",
            ],
            "answer": "A",
            "explanation": (
                "k-anonymity with k = 5 means that every group has at least 5 people with "
                "the same visible values. The smallest group counts, not the average. A "
                "group of exactly 5 is fine. Wider bands keep more rows, and leaving rows "
                "out keeps more detail. Invented patients would falsify the data."
            ),
            "learning_outcome": "Check and repair k-anonymity",
        },
        {
            "id": "10.3.2",
            "lesson": "10.3",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "A table meets k = 5. In one group, all 5 patients have the same diagnosis. "
                "A neighbour knows the age band and the district of a patient in this "
                "group. What does he learn?"
            ),
            "options": [
                "A) Nothing, because the table is 5-anonymous",
                "B) The name of the patient, but not the diagnosis",
                "C) The diagnosis of the patient",
                "D) The exact age of the patient, because the group is small",
            ],
            "answer": "C",
            "explanation": (
                "He still cannot tell which row it is, but he does not need to. k-anonymity "
                "hides which row belongs to a person. It does not hide a value that all "
                "rows of the group share. So check the variety of the sensitive values in "
                "each group too. This is called l-diversity."
            ),
            "learning_outcome": "Explain a limit of k-anonymity",
        },
        {
            "id": "10.3.3",
            "lesson": "10.3",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "A membership attack tries to tell whether a patient was in the training "
                "data. A value of 0.50 is guessing.\n"
                "\n"
                "  deep forest:    accuracy train 1.00, test 0.86, attack 0.78\n"
                "  shallow forest: accuracy train 0.87, test 0.85, attack 0.53\n"
                "\n"
                "What do you recommend?"
            ),
            "options": [
                "A) The shallow forest: it reveals much less about its patients.",
                "B) The deep forest, because it has the best accuracy on both parts.",
                "C) The deep forest, because an attack of 0.78 is still below 1.00.",
                "D) Neither, because a model that can be attacked at all must not be used.",
            ],
            "answer": "A",
            "explanation": (
                "The deep forest has learned its training patients by heart: it is "
                "perfectly sure about them and less sure about others. The attack uses "
                "exactly this difference. A simpler model shrinks the gap. For stronger "
                "protection with a stated limit, you need differential privacy."
            ),
            "learning_outcome": "Relate overfitting to privacy risk",
        },
        {
            "id": "10.3.4",
            "lesson": "10.3",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "A vendor offers synthetic patients that were made by a model from real "
                'records. "There is no real person in it, so data protection rules do not '
                'apply." What do you check first?'
            ),
            "options": [
                "A) Whether the synthetic table has more rows than the real one",
                "B) Whether some synthetic rows are near copies of real patients",
                "C) Whether the averages of all columns are different from the real ones",
                "D) Whether the vendor used the same random seed twice",
            ],
            "answer": "B",
            "explanation": (
                "A generator that learned from real records can repeat them, above all rare "
                "ones. So measure how close each synthetic row is to its nearest real row, "
                "and run a membership attack. Similar averages are wanted and say nothing "
                "about privacy. Synthetic data lowers the risk, but it is no proof of "
                "privacy."
            ),
            "learning_outcome": "Judge the privacy of synthetic data",
        },
        # ── Lesson 4: Model cards and bias audits ────────────────────────────
        {
            "id": "10.4.1",
            "lesson": "10.4",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "A fraud model flags 2.0% of low amounts, 2.5% of mid amounts and 9.0% of "
                "high amounts. Your limit for the demographic parity gap is 0.05. What is "
                "the result, and what do you look at next?"
            ),
            "options": [
                "A) The gap is 0.045 and passes. No further step is needed.",
                "B) The gap is 0.065 and fails. Lower all three rates to 2.0%.",
                "C) The gap is 0.005 and passes. Only neighbouring groups are compared.",
                (
                    "D) The gap is 0.07 and fails. Compare it with the real fraud rate in each "
                    "group."
                ),
            ],
            "answer": "D",
            "explanation": (
                "The gap is the highest rate minus the lowest: 0.090 - 0.020 = 0.070. This "
                "is above 0.05. A difference can have a good reason, if fraud really is "
                "more common among high amounts. Then false alarms and missed cases in each "
                "group tell you more. The check is the start of an investigation, not its "
                "end."
            ),
            "learning_outcome": "Compute and interpret a demographic parity gap",
        },
        {
            "id": "10.4.2",
            "lesson": "10.4",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "The recall of a fraud model is 1.00 for low amounts and 0.67 for high "
                "amounts. The test data has 4 fraud cases with low amounts and 3 with high "
                "amounts. What do you write in the bias audit?"
            ),
            "options": [
                (
                    "A) The model treats high amounts unfairly, because a gap of 0.33 is above "
                    "every limit."
                ),
                "B) The model is fair, because it finds most of the cases in both groups.",
                "C) Recall must be left out, because it is not a measure of fairness.",
                (
                    "D) One missed case explains the whole gap. Collect more fraud cases before "
                    "you judge."
                ),
            ],
            "answer": "D",
            "explanation": (
                "A recall of 0.67 is 2 of 3. If the third case had been found, both values "
                "would be 1.00. Report the counts beside the rates. A gap in small numbers "
                "is a reason to look closer, neither a proof nor an all-clear."
            ),
            "learning_outcome": "Report bias metrics with their sample sizes",
        },
        {
            "id": "10.4.3",
            "lesson": "10.4",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "In week 3, all amounts are twice as high as before. DriftMonitor reports "
                "for this column: PSI = 0.048 and a KS p-value of 0.000000000003. The "
                "limits are PSI > 0.2 and p < 0.001. How can the two tests disagree so "
                "much?"
            ),
            "options": [
                "A) The p-value is wrong, because it cannot be smaller than PSI.",
                "B) A few huge amounts push nearly all rows into the first PSI bin.",
                "C) PSI looks only at the average, and the average has not changed.",
                "D) The KS test always reports drift when there are more than 100 rows.",
            ],
            "answer": "B",
            "explanation": (
                "PSI counts rows in bins of equal width. If one amount is extremely large, "
                "the bins become very wide. Nearly all payments then fall into the first "
                "bin, before and after the change. The KS test compares the sorted values "
                "and sees the shift. DriftMonitor flags a column if one of the two limits "
                "is crossed, so this column counts as drifted."
            ),
            "learning_outcome": "Read PSI and KS results together",
        },
        # ── Lesson 5: Adversarial robustness ─────────────────────────────────
        {
            "id": "10.5.1",
            "lesson": "10.5",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "You attack a model on 500 rows. Before the attack it is right on 450 rows. "
                "After the attack it is wrong on 90 of these 450. What is the attack "
                "success rate (ASR)?"
            ),
            "options": [
                "A) 18%",
                "B) 28%",
                "C) 20%",
                "D) 80%",
            ],
            "answer": "C",
            "explanation": (
                "The ASR counts only rows that the model got right before: 90 / 450 = 20%. "
                "The other 50 rows were wrong without any attack. Including them would mix "
                "two things: how good the model is, and how easy it is to fool. The value "
                "28% counts all wrong rows, (50 + 90) / 500."
            ),
            "learning_outcome": "Compute an attack success rate",
        },
        {
            "id": "10.5.2",
            "lesson": "10.5",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "A student attacks a gradient boosting model with FGSM and estimates the "
                "slope with a step of 0.0001. All slopes are 0 and the attack changes "
                "nothing. The student concludes that the model is safe. What is the "
                "mistake?"
            ),
            "code": (
                "delta = 0.0001\n"
                "slope = (loss(X + delta) - loss(X - delta)) / (2 * delta)\n"
                "X_adv = X + epsilon * np.sign(slope)"
            ),
            "options": [
                "A) Trees change only at their split points. Use a larger step.",
                "B) FGSM works only on images, so the test proves nothing.",
                "C) The step must be smaller, because 0.0001 jumps over the change.",
                "D) The slope must be computed on the training rows, not on the test rows.",
            ],
            "answer": "A",
            "explanation": (
                "Measure the slope over the distance that the attack may move. The output "
                "of a tree is a staircase. With a tiny step you stay on the same stair, and "
                "the slope is 0. Exercise 5 therefore measures over the full epsilon. An "
                "attack that fails for technical reasons says nothing about safety. Test "
                "every attack on a model that you know to be weak."
            ),
            "learning_outcome": "Attack a tree model with a suitable slope estimate",
        },
        {
            "id": "10.5.3",
            "lesson": "10.5",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "PGD takes 10 steps of 0.05 and may change each value by at most epsilon = "
                "0.1. The attack below succeeds on almost every row. Why is the result not "
                "valid?"
            ),
            "code": (
                "X_adv = X.copy()\n"
                "for _ in range(10):\n"
                "    X_adv = X_adv + 0.05 * np.sign(loss_slope(X_adv))"
            ),
            "options": [
                "A) PGD must take only one step, otherwise it is the same as FGSM.",
                "B) After each step, the values must be brought back to within 0.1.",
                "C) np.sign must be left out, because it makes the steps too small.",
                "D) The attack must start from random rows instead of X.",
            ],
            "answer": "B",
            "explanation": (
                "Ten steps of 0.05 can move a value by 0.5, five times the permitted "
                "distance. Add X_adv = np.clip(X_adv, X - epsilon, X + epsilon) after each "
                "step. An attack without a limit always wins, because in the end it turns "
                "one transaction into a completely different one."
            ),
            "learning_outcome": "Keep a PGD attack inside its limit",
        },
        {
            "id": "10.5.4",
            "lesson": "10.5",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "Randomised smoothing adds noise with sigma = 0.25 to one row and lets the "
                "model vote many times. The lower bound for the share of the winning class "
                "is 0.95. The certified radius is sigma x norm.ppf(0.95), and "
                "norm.ppf(0.95) is 1.645. What do you get, and what does it certify?"
            ),
            "options": [
                (
                    "A) 0.41: within this distance, the original model without noise is always "
                    "right."
                ),
                "B) 0.24: the model is right for 24% of all rows.",
                "C) 0.95: the model resists 95% of all attacks.",
                (
                    "D) 0.41: within this distance, the vote of the smoothed model does not "
                    "change."
                ),
            ],
            "answer": "D",
            "explanation": (
                "0.25 x 1.645 = 0.41. The promise holds for the vote of the noisy copies, "
                "so you must also use this vote in production. It says that the answer "
                "stays the same, not that it is correct. More noise allows a larger radius, "
                "but costs accuracy."
            ),
            "learning_outcome": "Compute and interpret a certified radius",
        },
        # ── Lesson 6: Compliance automation ──────────────────────────────────
        {
            "id": "10.6.1",
            "lesson": "10.6",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                'A compliance schema says for Art 9: "model_card_exists AND '
                'drift_monitoring_active". Your artefacts are {"model_card_exists": True}. '
                "The audit counts a missing entry as False. What is the result?"
            ),
            "options": [
                "A) FAIL, because the second term is missing",
                "B) PASS, because the first term is True",
                "C) An error, because an entry is missing",
                "D) PASS with a warning, because one of two terms is True",
            ],
            "answer": "A",
            "explanation": (
                'AND means that every term must be true. A missing entry could mean "no", '
                'or "nobody has looked". For an audit it is safer to treat both as not '
                "fulfilled. The remediation list then names drift_monitoring_active, and "
                "somebody can deal with it."
            ),
            "learning_outcome": "Evaluate a compliance rule with missing evidence",
        },
        {
            "id": "10.6.2",
            "lesson": "10.6",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "Your compliance report says PASS for all rules. A colleague finds out that "
                'the entry "bias_audit_conducted": True was typed in by hand six months '
                "ago. What is the main weakness of the system?"
            ),
            "options": [
                "A) The rules are too simple, and a language model should decide instead.",
                "B) The report must be made every hour, so that the entry stays correct.",
                "C) The rules check a claim and not its evidence.",
                "D) There are too few regulations in the schema.",
            ],
            "answer": "C",
            "explanation": (
                "Rules can only be as good as their input. A True without a source, a date "
                "and a responsible person is only a claim. Better: read the value from the "
                "registry or from the last audit report. Running the check more often "
                "repeats the same old claim."
            ),
            "learning_outcome": "Ground compliance checks in evidence",
        },
        {
            "id": "10.6.3",
            "lesson": "10.6",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "DriftMonitor reports strong drift in the data of a credit model. The last "
                "bias audit was passed two weeks ago. In Exercise 6, on_drift_detected then "
                "sets bias_audit_conducted to False. Why?"
            ),
            "options": [
                "A) Drift proves that the model has become unfair.",
                "B) A bias audit is valid for only seven days.",
                "C) The value must be False before a model can be trained again.",
                "D) The old audit does not describe the new data.",
            ],
            "answer": "D",
            "explanation": (
                "A bias audit is a measurement on certain data. If customers or amounts "
                "change, the rates in each group may change as well. Drift does not prove "
                "unfairness. It only means that the old answer no longer applies, so the "
                "audit has to be repeated."
            ),
            "learning_outcome": "Explain why drift makes an earlier audit out of date",
        },
        {
            "id": "10.6.4",
            "lesson": "10.6",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "The compliance check is registered with Nexus. A tester notices that every "
                "model gets the same report. What must change?"
            ),
            "code": (
                "async def compliance_check(model_id: str) -> dict:\n"
                "    report = run_compliance_audit(pipeline_artefacts)\n"
                '    report["model_id"] = model_id\n'
                "    return report"
            ),
            "options": [
                "A) The handler must be registered once for each model.",
                "B) The handler must load the artefacts of the requested model_id.",
                "C) The report needs a new audit_id for each call.",
                "D) app.start() must be called before each request.",
            ],
            "answer": "B",
            "explanation": (
                "The handler takes the model_id, but only writes it into the report. The "
                "audit always uses the same dictionary. For the reader the report looks "
                "like a check of the requested model, which makes the mistake dangerous. "
                "Test a service with at least two different inputs that must give different "
                "results."
            ),
            "learning_outcome": "Make a compliance endpoint check the requested model",
        },
        # ── Lesson 7: Enterprise ML governance ───────────────────────────────
        {
            "id": "10.7.1",
            "lesson": "10.7",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "A policy engine has four BLOCKING rules and one WARNING rule for the age "
                "of the last audit. A model meets all BLOCKING rules, but its last audit "
                "was 120 days ago, and the limit is 90 days. What is the verdict in "
                "Exercise 7?"
            ),
            "options": [
                "A) APPROVED_WITH_WARNINGS",
                "B) APPROVED",
                "C) BLOCKED",
                "D) RETIRED",
            ],
            "answer": "A",
            "explanation": (
                "Only a broken BLOCKING rule stops a model. A broken WARNING rule lets it "
                "run, and the verdict says that something must be done. Somebody has to own "
                "these warnings, otherwise they pile up. Decide on purpose which rule "
                "belongs to which group."
            ),
            "learning_outcome": "Apply blocking and warning policies",
        },
        {
            "id": "10.7.2",
            "lesson": "10.7",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "A model is retired when two checks in a row report drift. The last five "
                "checks were: no, yes, no, yes, no. What happens, and what is the reason "
                "for this rule?"
            ),
            "options": [
                "A) The model is retired, because it had two alerts in total.",
                'B) The model is retired, because the last check was "no".',
                "C) Nothing: there were never two alerts in a row.",
                "D) Nothing, because a model can be retired only by its developer.",
            ],
            "answer": "C",
            "explanation": (
                "A single alert can come from an unusual day. Two in a row are a stronger "
                "sign. The rule has a price: real drift is recognised one check later. "
                "Alerts that come and go, as here, are still a reason to look at the data."
            ),
            "learning_outcome": "Trace an automatic retirement rule",
        },
        {
            "id": "10.7.3",
            "lesson": "10.7",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "Two banks share one service, and each bank has its own GovernanceEngine. "
                "In both organisations the ML agent has the address D1-R1. What is the risk "
                "in the code below?"
            ),
            "code": (
                "def request_access(address, bank, item):\n"
                "    engine = engines[bank]\n"
                "    return engine.check_access(address, item, TrustPosture.SUPERVISED)"
            ),
            "options": [
                "A) The address of an Alpha agent is also valid at Beta.",
                (
                    "B) check_access refuses every request, because two engines run at the same "
                    "time."
                ),
                "C) Addresses change with every request, so the call fails at random.",
                "D) There is no risk, because an address is unique in the whole world.",
            ],
            "answer": "A",
            "explanation": (
                "An address is unique only within one organisation. If the service sends "
                "the address of the Alpha agent to the engine of Beta, that engine sees its "
                "own agent. In Exercise 7, request_access gets the name of the role and "
                "refuses a role that the bank does not have. In practice, the bank of the "
                "caller must come from the login and not from the request."
            ),
            "learning_outcome": "Keep two organisations apart in a shared service",
        },
        {
            "id": "10.7.4",
            "lesson": "10.7",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "After an update, genuine payments with high amounts cause far more false "
                "alarms. The model alone gives 0.1% false alarms in all groups. A new rule "
                "also flags every payment above a certain amount. What do you do?"
            ),
            "options": [
                "A) Train the model again with more payments of high amounts.",
                "B) Take the model out of use and keep the rule.",
                "C) Raise the limit for the fairness gap until the check passes.",
                "D) Take out the rule and repeat the bias audit.",
            ],
            "answer": "D",
            "explanation": (
                "Require an audit for new rules as well. What customers experience is the "
                "decision of the whole system: model and rules together. The comparison "
                "without the rule shows where the gap comes from. So the audit must cover "
                "the system, and a new rule needs the same check as a new model."
            ),
            "learning_outcome": "Find the cause of a bias incident in a system of model and rules",
        },
        # ── Lesson 8: Capstone ───────────────────────────────────────────────
        {
            "id": "10.8.1",
            "lesson": "10.8",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "Each prediction of the federated model adds fresh noise and uses up "
                "privacy budget. For 10,000 rows, a report says epsilon = 1,337, but the "
                "true value is 2,542. What was overlooked?"
            ),
            "code": (
                "labels = fed_model.predict(X_test)\n"
                "scores = fed_model.predict_proba(X_test)[:, 1]"
            ),
            "options": [
                "A) Epsilon must be multiplied by the number of banks.",
                "B) The accuracy uses up budget as well, because it is a second result.",
                "C) predict() also calls predict_proba() and adds noise.",
                "D) The noise is too small, so epsilon must be doubled.",
            ],
            "answer": "C",
            "explanation": (
                "Two answers about the same row reveal more than one. Call predict_proba "
                "once, keep the result and derive the class from it. Both numbers are far "
                "too high in any case: an epsilon in the thousands protects nobody. That is "
                "why the capstone does not claim any privacy for its final model."
            ),
            "learning_outcome": "Count how often a privacy budget is used",
        },
        {
            "id": "10.8.2",
            "lesson": "10.8",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A reviewer stops the deployment script below, although all policies pass "
                "today. Why?"
            ),
            "code": (
                "version = await registry.register_model(name, artifact, metrics=metrics)\n"
                'await registry.promote_model(name, version.version, "production")\n'
                "if not policies_pass(version):\n"
                '    print("Policy check failed")'
            ),
            "options": [
                "A) A model must be promoted twice, once for each environment.",
                "B) The model is in production before the policies are checked.",
                "C) The policies must be checked before the model is registered.",
                (
                    "D) promote_model checks the policies itself, so the second step is not "
                    "needed."
                ),
            ],
            "answer": "B",
            "explanation": (
                "In this order, a model that breaks a policy is already in use when "
                "somebody notices. Register it first: it starts in staging, where nobody "
                "depends on it. Check the policies, and promote it only if all of them "
                "pass. ModelRegistry does not know your policies, so your code must make "
                "this decision."
            ),
            "learning_outcome": "Put the policy check before the promotion",
        },
        {
            "id": "10.8.3",
            "lesson": "10.8",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "The capstone tests a federated model with noise, but deploys a model that "
                "was trained on the pooled data of all banks. The draft of the attestation "
                'says "trained with differential privacy". What is right?'
            ),
            "options": [
                "A) The statement is false for the model that is deployed.",
                (
                    "B) The statement is fine, because one of the models used differential "
                    "privacy."
                ),
                "C) The statement is fine if the epsilon of the test is added.",
                "D) The attestation should not mention privacy at all.",
            ],
            "answer": "A",
            "explanation": (
                "Every sentence of an attestation must describe the system that is in use. "
                "Tests with other models may be mentioned, if they are clearly marked. In "
                "the capstone, both privacy fields are False, and a note explains what was "
                "tested. Saying nothing would hide a fact that customers care about."
            ),
            "learning_outcome": "Describe the deployed system truthfully in an attestation",
        },
        {
            "id": "10.8.4",
            "lesson": "10.8",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "The checklist of your capstone shows 10 of 12 items as met. Open are a "
                "person who reviews flagged transactions, and a recovery plan. Your manager "
                'wants to see "COMPLIANT". What do you hand in?'
            ),
            "options": [
                "A) COMPLIANT, because 10 of 12 is more than 80%",
                "B) COMPLIANT, with the two items removed from the list",
                "C) NON_COMPLIANT, with the two gaps and a plan",
                "D) No report, until all 12 items are met",
            ],
            "answer": "C",
            "explanation": (
                "A legal requirement is met or not, and a good average does not replace a "
                "missing one. Name a responsible person and a date for each gap. An open "
                "list with a plan is useful: management can decide whether the system waits "
                "or runs with limits. Removing items would hide a risk from the people who "
                "carry the responsibility."
            ),
            "learning_outcome": "Report open compliance gaps honestly",
        },
        {
            "id": "10.8.5",
            "lesson": "10.8",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "In the test data, 0.2% of the transactions are fraud. A model has an "
                "accuracy of 99.8%. Your manager is impressed. What do you say?"
            ),
            "options": [
                "A) The model is nearly perfect, because only 0.2% are wrong.",
                "B) A model that never reports fraud also reaches 99.8%.",
                "C) The accuracy must be compared with the one on the training data.",
                "D) The model needs adversarial training to pass 99.9%.",
            ],
            "answer": "B",
            "explanation": (
                "With rare events, accuracy says almost nothing. Recall tells you how many "
                "of the frauds are found, and precision tells you how many alarms are real. "
                'Compare every result with the simplest possible rule: here, "never report '
                'fraud".'
            ),
            "learning_outcome": "Choose suitable metrics for rare events",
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
