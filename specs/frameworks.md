# Kailash Framework Coverage

ASCENT is powered by the Kailash Python SDK. This spec captures which Kailash package is taught in which module, the exact classes and engines students touch, and the minimum version pin enforced in `pyproject.toml`.

## Package × Module Matrix

| Package              | Floor (pyproject.toml) | Modules             | Key surface area students use                                                                      |
| -------------------- | ---------------------- | ------------------- | -------------------------------------------------------------------------------------------------- |
| `kailash` (Core SDK) | `>=2.8.5`              | M2-M9               | `WorkflowBuilder`, `LocalRuntime`, `PythonCodeNode`, `Node`, `@register_node`, `ConnectionManager` |
| `kailash-ml`         | `>=0.9.0`              | M1-M10              | 13 engines + 6 ML agents + `RLTrainer` + `OnnxBridge` + `interop`                                  |
| `kailash-dataflow`   | `>=2.0.7`              | M3                  | `@db.model`, `field()`, `db.express` CRUD                                                          |
| `kailash-nexus`      | `>=2.0.1`              | M4, M5, M6, M9, M10 | `Nexus`, auth (RBAC/JWT), middleware, plugins                                                      |
| `kailash-kaizen`     | `>=2.7.3`              | M5, M6, M9, M10     | `Signature`, `InputField`, `OutputField`, `BaseAgent`, `Delegate`, `ReActAgent`, `Pipeline`        |
| `kaizen-agents`      | `>=0.9.2`              | M5, M6, M9, M10     | 6+ specialised agents, coordination patterns, ML agents                                            |
| `kailash-pact`       | `>=0.8.1`              | M6, M10             | `GovernanceEngine`, `PactGovernedAgent`, `Address`, enforcement, costs                             |
| `kailash-align`      | `>=0.3.1`              | M6, M9, M10         | `AlignmentPipeline`, `AlignmentConfig`, `AdapterRegistry`, merge, `evaluator`                      |
| `kailash-mcp`        | `>=0.2.3`              | M5, M9              | `MCPServer`, tool registration                                                                     |

Total: 8 Kailash packages, all exercised across the curriculum.

## kailash-ml: 13 Engines

Students encounter every kailash-ml engine across the programme:

| Engine                  | Introduced in | Used for                                                                                   |
| ----------------------- | ------------- | ------------------------------------------------------------------------------------------ |
| `DataExplorer`          | M1            | Automated data profiling, correlation matrices, alert configuration                        |
| `PreprocessingPipeline` | M1            | Null handling, encoding, scaling, imputation                                               |
| `ModelVisualizer`       | M1            | Histograms, scatter, bar, heatmap, line, calibration, feature importance, training history |
| `FeatureEngineer`       | M2            | Domain-rule feature generation + selection                                                 |
| `FeatureStore`          | M2            | Point-in-time feature retrieval, versioning, leakage prevention                            |
| `ExperimentTracker`     | M2            | Run lifecycle, metric logging, causal inference logging                                    |
| `TrainingPipeline`      | M3            | End-to-end training orchestration                                                          |
| `HyperparameterSearch`  | M3            | Bayesian optimisation with `SearchSpace`                                                   |
| `ModelRegistry`         | M3            | Versioning, staging → production promotion, `ModelSignature`                               |
| `AutoMLEngine`          | M4            | Automated feature search, model selection                                                  |
| `EnsembleEngine`        | M4            | `blend()`, `stack()`, `bag()`, `boost()` for anomaly ensembles                             |
| `DriftMonitor`          | M4            | PSI, KS test, performance degradation, `set_reference_data`, `check_drift`                 |
| `InferenceServer`       | M4            | Multi-framework model serving                                                              |
| `OnnxBridge`            | M4, M7, M8    | `export()`, `validate()`, ONNX conversion for serving                                      |
| `RLTrainer`             | M6, M10       | PPO, Q-learning, DQN with environment registry                                             |

Plus the 6 ML agents (introduced in M5): `DataScientist`, `FeatureEngineer`, `ModelSelector`, `Evaluator`, `Deployer`, and one domain-specific agent.

## Canonical API Forms

The API forms below are the installed-version truth for kailash-ml 0.9.0 and related packages. Specs and exercises MUST match these. If the installed API changes, this file MUST be updated in the same commit as the code update (spec-first-instance rule).

### DriftMonitor

```python
from kailash_ml import DriftMonitor, DriftSpec

monitor = DriftMonitor(spec=DriftSpec(...))
monitor.set_reference_data("model_v1", reference_df)  # NOT set_reference
monitor.check_drift("model_v1", live_df)
monitor.schedule_monitoring("model_v1", interval_minutes=60)
```

**Historical note**: Prior to 2026-04-13 the programme used `set_reference()`. The method was renamed to `set_reference_data()`. Any lingering `set_reference(` references in decks, textbook, modules, or skills are stale and MUST be fixed per Zero-Tolerance Rule 1. Template-synced files are tracked upstream as kailash-py#440 — see `deferrals.md`.

### OnnxBridge

```python
from pathlib import Path
from kailash_ml import OnnxBridge

bridge = OnnxBridge()
bridge.export(model=model, output_path=Path("model.onnx"), input_shape=(1, 3, 224, 224))
bridge.validate(onnx_path=Path("model.onnx"))
```

**Note**: `output_path` MUST be a `pathlib.Path`, not a `str`. This is an installed-version constraint, not a spec preference.

### MCPServer

Two equivalent import paths resolve to the same class:

```python
from kailash_mcp import MCPServer         # short form
from kailash_mcp.server import MCPServer  # explicit form
```

Both resolve to `<class 'kailash_mcp.server.MCPServer'>`. The quiz answer key treats the short form as canonical; the explicit form is a valid distractor but not the "bug."

### Nexus

```python
from kailash_nexus import Nexus

app = Nexus()
app.register(my_workflow)       # register BEFORE start
app.start()                     # then start
session = app.create_session()  # unified session across channels
```

Order matters: registration before start. See `.claude/rules/patterns.md`.

### Kaizen Delegate

```python
import os
from dotenv import load_dotenv
load_dotenv()

from kaizen_agents import Delegate

delegate = Delegate(model=os.environ["OPENAI_PROD_MODEL"])
```

Model name MUST come from `.env`, not hardcoded. See `.claude/rules/env-models.md`.

## Sourcing Updates

Whenever a Kailash package releases a new version that changes student-facing API:

1. Bump the floor in `pyproject.toml` + re-run `uv sync`.
2. Re-run `tests/test_imports.py` to detect broken entry points.
3. Update this spec file in the same commit as the version bump.
4. Update affected `module-ascentNN.md` specs if the change touches module content.
5. Update `.claude/skills/project/ml-quick-reference.md` if the change touches the quick-reference.
6. Surface any still-broken upstream surface area in `deferrals.md`.

## Verification

Every version floor claimed in this spec has a matching assertion in `tests/test_imports.py`, which runs on every CI run and imports each claimed entry point. This converts the "declared = imported" rule from `.claude/rules/dependencies.md` into a live verification loop.
