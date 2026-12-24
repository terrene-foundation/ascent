# Curriculum Structure

## Identity

- **Programme name**: ASCENT — ML Engineering from Foundations to Mastery
- **Authority**: Terrene Open Academy, Terrene Foundation (Singapore CLG)
- **Licence**: Apache-2.0 (code), CC BY 4.0 (specifications)
- **Powered by**: Kailash Python SDK
- **Prior names** (do not use): PCML, PCMLE, any SMU/SSG references — see `.claude/rules/terrene-naming.md` and `.claude/rules/independence.md`
- **Audience**: Working professionals, zero Python prerequisite → masters-level ML engineering
- **Certification structure**: Foundation Certificate (M1-M6) + Advanced Certificate (M7-M10)

## Shape

- **10 modules × 8 exercises each = 80 exercises**
- **Contact hours**: ~4 hours per exercise, ~320 total
- Each exercise delivered in three formats (local, notebook, colab) — see `delivery-contract.md`. Total artefact count: 240 exercise files.

## Design Principles

Distilled from 5 rounds of red team review on the expanded curriculum (v1 → v5):

1. **Tangible results from Lesson 1** — `pl.read_csv()` + `df.shape` + `df.describe()`, not abstract workflow infrastructure. Students must see real numbers move on screen before they see any orchestration primitive.
2. **Python through data** — every concept grounded in data manipulation. No abstract "hello world" exercises. Students learn list comprehensions while cleaning taxi data, not while counting prime numbers.
3. **Kailash engines before Kailash infrastructure** — `DataExplorer`, `PreprocessingPipeline`, `ModelVisualizer` (M1) come before `WorkflowBuilder` and custom nodes (M3). Engines give immediate value; infrastructure rewards patience.
4. **Progressive depth** — M1-M6 walk the full ML lifecycle end-to-end at introductory depth. M7-M10 go deep on DL, NLP, fine-tuning and alignment, and governance for students who finished the Foundation certificate.
5. **Each lesson: what WORKS / what the weakest student needs** — every exercise is scaffolded so that even the weakest student can succeed, but the ceiling extends to masters-level.
6. **Capstone = integration, not from-scratch** — capstones stitch together prior lesson outputs; scaffolding INCREASES for capstones to keep the integration cognitive load manageable.
7. **Feature Engineering as unifying narrative** — the programme traces feature engineering across the spectrum: manual (M2-M3) → automated (M4) → architecture-driven (M7) → learned & contextual (M8) → aligned (M9-M10). This is the through-line that unifies otherwise-disparate modules.

## Scaffolding Curve

Scaffolding is the proportion of solution code that is given to the student vs blanks/hints they must complete. It decreases with module number in the Foundation Certificate (progressive disclosure). In the Advanced Certificate it stays low throughout because prior M1-M6 competence is assumed.

| Module   | Scaffolding | Target code given   | What is stripped                     |
| -------- | ----------- | ------------------- | ------------------------------------ |
| ASCENT01 | ~70%        | Near-complete       | Key arguments, blanks for parameters |
| ASCENT02 | ~60%        | Most code           | Arguments + some method calls        |
| ASCENT03 | ~50%        | Half                | Method calls + setup                 |
| ASCENT04 | ~40%        | Light               | Setup + calls + logic                |
| ASCENT05 | ~30%        | Structure + imports | Most logic                           |
| ASCENT06 | ~20%        | Imports + comments  | Students build from API reference    |
| ASCENT07 | ~30%        | Structure + imports | Most implementation                  |
| ASCENT08 | ~30%        | Structure + imports | Most implementation                  |
| ASCENT09 | ~25%        | Minimal structure   | Students build from documentation    |
| ASCENT10 | ~20%        | Imports + comments  | Students build from API reference    |

**Exception: capstones.** Integration exercises use +10-20% extra scaffolding vs the module's baseline because the cognitive load of stitching prior lesson outputs exceeds the load of any single lesson. M6.8 and M10.8 explicitly run at ~40% scaffolding regardless of the module's baseline.

## Certificate Structure

### Foundation Certificate — M1 through M6

- 48 lessons, ~192 contact hours
- Ends with a full governed ML platform capstone (M6.8) integrating every Foundation skill
- Graduates can ship an end-to-end classical ML system with data pipeline, governance envelope, and multi-channel deployment

### Advanced Certificate — M7 through M10

- 32 lessons, ~128 contact hours
- Prerequisites: Foundation Certificate or equivalent demonstrated competence
- Ends with a regulated AI system (M10.8) that brings the governance, privacy and monitoring lessons together
- Graduates can ship a production-grade, governance-compliant deep learning or LLM system

## Feature Engineering Spectrum

The programme traces the evolution of feature engineering across the entire curriculum as a unifying narrative.

| Stage                | Module | Approach                                            | Representative technique                       |
| -------------------- | ------ | --------------------------------------------------- | ---------------------------------------------- |
| Manual               | M2-M3  | Domain expert creates features by hand              | `FeatureEngineer.generate()` with domain rules |
| Automated            | M4     | Unsupervised learning finds structure in the data   | `ClusteringEngine`, topic models               |
| Architecture-driven  | M7     | Neural network learns features internally           | CNN filters, learned embeddings                |
| Learned & contextual | M8     | Attention mechanisms create dynamic features        | Transformer self-attention                     |
| Aligned              | M9-M10 | Features shaped by human preferences and governance | DPO alignment, PACT operating envelopes        |

This narrative is required knowledge — every module introduction must orient students on which stage of the spectrum the current module occupies.

## Progression Map

```
M1:  Zero Python → Data exploration with Polars + Kailash engines
M2:  Statistics → Experiment design with ExperimentTracker + FeatureStore
M3:  Supervised ML → Production with WorkflowBuilder + ModelRegistry + DataFlow
M4:  Unsupervised + NLP intro → Monitoring with ClusteringEngine + DriftMonitor + Nexus
M5:  LLM Agents → Deployed at scale with Kaizen + MCP
M6:  Alignment + Governance → Full platform capstone with Align + PACT + RL
M7:  Deep learning from neurons to CNNs → ONNX serving with OnnxBridge
M8:  Text → Transformers → Transfer learning with AutoMLEngine
M9:  LoRA → DPO + GRPO → Safety evaluation → Alignment pipeline with Align
M10: PACT governance → Privacy + robustness → Compliance → Regulated AI system
```

## Source of Truth

The canonical expanded curriculum draft lives at `workspaces/curriculum/briefs/expanded-curriculum-v5.md`. This spec file, along with the per-module spec files, distils that draft into authoritative domain truth. If the module specs and the v5 brief disagree, the module specs win and the brief is updated — see `rules/specs-authority.md` MUST Rule 5 (first-instance updates).
