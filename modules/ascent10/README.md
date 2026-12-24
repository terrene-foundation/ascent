# Module 10: AI Governance, Safety & Enterprise

**Kailash**: PACT (GovernanceEngine, PactGovernedAgent), kailash-ml (DriftMonitor, InferenceServer), Kaizen (Signature), DataFlow, Nexus | **Scaffolding**: 20%

**Prerequisites**: M6 (GovernanceEngine, AlignmentPipeline, DPO, RL, PACT basics), M9 (LoRA, DPO derivation, GRPO, safety evaluation, inference optimisation)

## Lecture (3h)

- **10A** Cross-Org Governance: federated PACT structures, KSP bridges, delegation chaining, breach simulation
- **10B** Federated Learning & Privacy: FedAvg, differential privacy (Gaussian mechanism, moments accountant), privacy-utility trade-offs
- **10C** Privacy-Preserving ML: k-anonymity, membership inference attacks and defences, synthetic data, PDPA/GDPR alignment
- **10D** Compliance Artefacts: model cards, dataset datasheets, bias audits, system cards, EU AI Act Annex IV, ISO/IEC 42001
- **10E-H** Adversarial Robustness & Enterprise: FGSM, PGD, adversarial training, randomised smoothing, regulatory compliance automation, multi-tenant ML governance, regulated AI deployment

## Lab (3h) — 8 Exercises

| Ex  | Title                                             | Objective                                                                                                                                                                             | Key Frameworks                                                                              |
| --- | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| 1   | Multi-Organisation Governance                     | Build cross-organisation governance with two PACT engines (MAS regulator + bank), KSP bridge, delegation chaining CEO→compliance→agent, and breach simulation                         | PACT: GovernanceEngine, PactGovernedAgent                                                   |
| 2   | Federated Learning with Privacy Guarantees        | Implement FedAvg from scratch across 3 virtual hospital clients, add Gaussian-noise differential privacy with moments accountant, and integrate with PACT + InferenceServer           | kailash-ml: InferenceServer, DriftMonitor; PACT: PactGovernedAgent, GovernanceEngine        |
| 3   | Privacy-Preserving ML and Data Minimisation       | Implement k-anonymity, a membership inference attack and a defence with a simpler forest, Gaussian copula synthetic data, and PACT-governed inference with clearance checks           | PACT: GovernanceEngine, PactGovernedAgent                                                   |
| 4   | Model Cards, Datasheets, and Compliance Artefacts | Generate model cards, dataset datasheets, bias audits (demographic parity, equalised odds), system cards with EU AI Act risk mapping, and DriftMonitor post-deployment reports        | Kaizen: Signature; kailash-ml: DriftMonitor                                                 |
| 5   | Adversarial Robustness and Attacks                | Implement FGSM and PGD evasion attacks, adversarial training, data poisoning and how to spot suspicious labels, and certified robustness via randomised smoothing                     | scikit-learn and NumPy (attacks written from scratch)                                       |
| 6   | Regulatory Compliance Automation with PACT        | Define multi-regulation compliance schemas as Signatures, write a rule-based audit function, trigger audits from DriftMonitor alerts, and deploy as a Nexus endpoint                  | Kaizen: Signature; kailash-ml: DriftMonitor; PACT: GovernanceEngine; Nexus                  |
| 7   | Enterprise ML Governance at Scale                 | Build a model governance registry via DataFlow, implement automated retirement on drift, enforce one governance engine for each organisation, and simulate a bias incident            | DataFlow: @db.model, db.express; kailash-ml: DriftMonitor; PACT; Nexus                      |
| 8   | Capstone — Regulated AI System End-to-End         | Combine federated training, compliance artefacts, adversarial hardening, governance registry, and governed Nexus deployment into a practice JSON attestation that lists the open gaps | PACT: GovernanceEngine, PactGovernedAgent; kailash-ml: DriftMonitor, InferenceServer; Nexus |

## Learning Outcomes

By the end of this module, students can:

- Model cross-organisational governance with federated PACT engines, KSP bridges, and delegation chains
- Implement FedAvg with differential privacy and account for privacy budget across training rounds
- Apply k-anonymity, synthetic data generation, and membership inference defences to regulated datasets
- Draft model cards, dataset datasheets, system cards and bias audits. They help with the technical documentation that the EU AI Act asks for in high-risk systems, from December 2027
- Implement FGSM, PGD, and randomised smoothing, and interpret certified robustness as a regulatory metric
- Write a rule-based compliance audit that maps governance artefacts to multi-regulation requirements automatically
- Design enterprise-scale ML governance with automated retirement, multi-tenancy isolation, and audit trails
- Assemble a governed AI system from all M10 parts and write an attestation that lists its remaining gaps

## Datasets

- `data/ascent04/credit_card_fraud.parquet` — Card fraud (Exercises 2, 4, 5, 7 and 8: federated learning, bias audits, attacks, governance, capstone)
- `data/ascent02/icu_patients.parquet` — ICU patient records (Exercise 3: k-anonymity, membership attacks, synthetic data)
- `data/ascent10/sg_company_reports.parquet` — SG company text (Exercise 4: dataset datasheet)

Exercises 1 and 6 define their organisations and rules in the exercise itself, and load no data file.
