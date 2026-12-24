# ASCENT10 — AI Governance, Safety & Enterprise

_Once you build a powerful system, how do you keep it safe, useful, and accountable?_

| Attribute     | Value                                                               |
| ------------- | ------------------------------------------------------------------- |
| Certificate   | Advanced (final module)                                             |
| Position      | 10 / 10                                                             |
| Scaffolding   | ~20% (imports and comments only, students build from API reference) |
| Prerequisites | Foundation Certificate (above all M6), ASCENT09                     |
| Time          | ~32 contact hours (8 exercises × 4h)                                |
| Quiz          | `modules/assessment/quizzes/quiz_ascent10.py`                       |

## Learning Outcomes

On completing M10 a student can:

1. Model governance across two organisations with separate PACT engines, a sharing policy and a chain of delegation
2. Implement FedAvg with clipping and noise, and account for the privacy budget
3. Apply k-anonymity, test a model with a membership attack, and judge synthetic data
4. Write model cards, datasheets, bias audits and system cards that claim only what is true
5. Attack a model with FGSM and PGD, defend it with adversarial training, and compute a certified radius
6. Turn regulations into rules, run a compliance audit, and repeat it when the data drifts
7. Run a model registry with blocking and warning policies, automatic retirement and separated organisations
8. Deliver a governed system with a practice attestation that lists its remaining gaps

## Lesson Inventory

| #    | Lesson                               | Theory                                                        | Kailash SDK                                                            | Exercise                                        |
| ---- | ------------------------------------ | ------------------------------------------------------------- | ---------------------------------------------------------------------- | ----------------------------------------------- |
| 10.1 | Multi-Organisation Governance        | Sharing policies, clearance and posture, monotonic tightening | `GovernanceEngine`, `PactGovernedAgent`, `compile_org()`               | Regulator and bank with two engines             |
| 10.2 | Federated Learning with Privacy      | FedAvg, clipping, Gaussian noise, privacy budget              | `GovernanceEngine`, `InferenceServer`, `DriftMonitor`                  | FedAvg with differential privacy                |
| 10.3 | Privacy-Preserving ML                | k-anonymity, membership inference, synthetic data             | `GovernanceEngine`, `PactGovernedAgent`                                | Privacy tests on patient records                |
| 10.4 | Model Cards and Compliance Artefacts | Model cards, datasheets, demographic parity, equalised odds   | `Signature` (as a schema), `DriftMonitor`                              | Documents and a bias audit for a fraud model    |
| 10.5 | Adversarial Robustness               | FGSM, PGD, poisoning, randomised smoothing                    | None (scikit-learn and NumPy)                                          | Attacks and defences from scratch               |
| 10.6 | Compliance Automation with PACT      | Rules for EU AI Act, MAS TRM, AI Verify and PDPA              | `Signature` (as a schema), `DriftMonitor`, `GovernanceEngine`, `Nexus` | Rule-based audit, triggered by drift            |
| 10.7 | Enterprise ML Governance             | Policies, retirement, separated organisations, incidents      | `DataFlow`, `DriftMonitor`, `GovernanceEngine`                         | Governance registry and bias incident           |
| 10.8 | Advanced Capstone                    | All parts of M10 in one governed system                       | `ModelRegistry`, `InferenceServer`, `GovernanceEngine`, `Nexus`        | Regulated AI system with a practice attestation |

## Datasets

- `ascent04/credit_card_fraud` (10.2, 10.4, 10.5, 10.7, 10.8)
- `ascent02/icu_patients` (10.3)
- `ascent10/sg_company_reports` (10.4)
- 10.1 and 10.6 define their organisations and rules in the exercise and load no file

## Kailash Surface Area

| Package            | Floor     | Used for                                                                        |
| ------------------ | --------- | ------------------------------------------------------------------------------- |
| `kailash`          | `>=2.8.5` | `ConnectionManager`; governance settings and the audit log in `kailash.trust`   |
| `kailash-pact`     | `>=0.8.1` | `GovernanceEngine`, `PactGovernedAgent`, `compile_org()`, envelopes, clearances |
| `kailash-ml`       | `>=0.9.0` | `DriftMonitor`, `ModelRegistry`, `InferenceServer`                              |
| `kailash-kaizen`   | `>=2.7.3` | `Signature` as the schema of a document or check; no agent runs                 |
| `kailash-dataflow` | `>=2.0.7` | `@db.model`, `db.express` (10.7)                                                |
| `kailash-nexus`    | `>=2.0.1` | `register_handler` (10.6, 10.8); the server is not started                      |

## PACT Grammar (Reinforced)

Same as M6 — see `specs/module-ascent06.md` § PACT Grammar. M10 teaches the grammar of Department, Team and Role at the _design level_, not just the API level: students must compile an organisation from a YAML spec and defend who answers for whom.

## M10 vs M6 — The Deepening

M6 taught "can wrap an agent in PACT." M10 teaches "can design the governance of a production system."

- **M6** — one organisation, envelopes and clearances, a governed agent, an audit trail
- **M10** — several organisations, privacy, robustness, compliance rules, policies for many models, and an attestation

## Pedagogy Notes

- **Feature Engineering Spectrum: Aligned stage.** M10 closes the feature-engineering narrative: what a model may see and do is shaped by governance (clearances, envelopes, data minimisation).
- **Advanced Cert finale**: 10.8 is the capstone for the Advanced Certificate and the full programme. It brings federated learning, documents, robustness, policies and governed serving into one system.
- **Governance = verifiable claims, not vibes**: a claim counts only with evidence, such as a check that ran or a number that was measured. The 10.8 attestation is a practice document. Its verdict is NON_COMPLIANT and it names the open gaps (human oversight, availability).
- **Audit trail**: engines keep one only when they are created with the sqlite store. The exercises print the number of entries beside the integrity check.
- **Differential privacy is tested, not deployed**: in 10.8 the noise costs accuracy and the budget for all test rows is in the thousands, so the deployed model is trained on pooled data and the attestation says so.

## Active Deferrals

See `deferrals.md` § D1 — M10 exercises use raw `sklearn` for a substrate classifier in 10.2, 10.3, 10.4, 10.5, 10.7 and 10.8. The sklearn substrate is a simple fixed backbone that lets students focus on governance without the confounding variable of choosing a model. Retrofit candidates: replace with `TrainingPipeline` + `ModelRegistry` lookup when kailash-ml ships the equivalent classification engines.

Scope guard: new exercises in M10 MUST NOT add new sklearn usage. The deferral covers the existing substrate only.

## Certificate Gate

Completing M10.8 (with all four capstone rubric dimensions met and a full PACT governance envelope — see `assessment.md`) is the gate for the Advanced Certificate.

## Source of Truth

The exercises in `modules/ascent10/` and its `README.md`. `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 10 describes an earlier plan (LoRA, DPO, RL, merging). Those topics are taught in M6 and M9.
