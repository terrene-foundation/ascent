# ASCENT Specifications Index

Canonical source of domain truth for the ASCENT programme — the ML Engineering curriculum powered by the Kailash Python SDK.

Specs describe **what the programme is and does**, not how sessions build it. Process artefacts live in `workspaces/`.

## Cross-Cutting

| File                      | Domain        | Description                                                                         |
| ------------------------- | ------------- | ----------------------------------------------------------------------------------- |
| `curriculum-structure.md` | Programme     | 10-module architecture, certificate split, scaffolding curve, design principles     |
| `delivery-contract.md`    | Delivery      | Three-format requirement (local/notebook/colab), shared data loader, authoring flow |
| `frameworks.md`           | Kailash stack | Which Kailash package is used in which module, with version floors                  |
| `datasets.md`             | Data          | Master dataset catalogue — sources, sizes, hosting, relevance                       |
| `assessment.md`           | Assessment    | Quizzes, capstones, certification gates, AI-resilient design                        |
| `deferrals.md`            | Known gaps    | Upstream SDK gaps accepted as documented deferrals with issue links                 |

## Modules

| File                 | Module   | Title                                        | Certificate | Scaffolding |
| -------------------- | -------- | -------------------------------------------- | ----------- | ----------- |
| `module-ascent01.md` | ASCENT01 | Foundations — Statistics, Probability & Data | Foundation  | 70%         |
| `module-ascent02.md` | ASCENT02 | Feature Engineering & Experiment Design      | Foundation  | 60%         |
| `module-ascent03.md` | ASCENT03 | Supervised ML — Theory to Production         | Foundation  | 50%         |
| `module-ascent04.md` | ASCENT04 | Unsupervised ML, Anomaly Detection & NLP     | Foundation  | 40%         |
| `module-ascent05.md` | ASCENT05 | LLMs, AI Agents & RAG Systems                | Foundation  | 30%         |
| `module-ascent06.md` | ASCENT06 | Alignment, Governance, RL & Production       | Foundation  | 20%         |
| `module-ascent07.md` | ASCENT07 | Deep Learning                                | Advanced    | 30%         |
| `module-ascent08.md` | ASCENT08 | NLP & Transformers                           | Advanced    | 30%         |
| `module-ascent09.md` | ASCENT09 | Fine-Tuning, Alignment & RL                  | Advanced    | 25%         |
| `module-ascent10.md` | ASCENT10 | AI Governance, Safety & Enterprise           | Advanced    | 20%         |

## Read Protocol

Phase commands MUST read `_index.md` first, then load only the files relevant to the current work. See `.claude/rules/specs-authority.md` for the full protocol.

- `/analyze`, `/todos`, `/implement` on module work → read the matching `module-ascentNN.md` + `delivery-contract.md`
- Dataset changes → `datasets.md` + affected module specs
- Framework upgrade → `frameworks.md` + `deferrals.md` + affected module specs
- Assessment edits → `assessment.md` + the module that owns the quiz
- Global structural changes → `curriculum-structure.md`
