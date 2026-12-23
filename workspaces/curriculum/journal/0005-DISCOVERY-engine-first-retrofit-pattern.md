# DISCOVERY — Engine-first retrofit pattern for from-scratch modules

**Date**: 2026-04-13
**Source**: M7/M8/M9 retrofit work in session 17

## The pattern

When a module teaches concepts "from scratch" (hand-rolled NumPy, manual gradient descent, TF-IDF loops), the engine-first retrofit follows this two-phase structure:

**Phase 1 (preserve)**: Exercises that build the concept from scratch (e.g., M7 ex_1-6 for backprop, convolutions, optimizers) stay as-is. These are pedagogically valid — students need to see the math before trusting an engine.

**Phase 2 (bridge)**: The capstone or late-module exercise (e.g., M7 ex_7/8) wraps the SAME concept in the Kailash engine layer, demonstrating that everything they built by hand is what the engine does automatically. The canonical pipeline:

```
FeatureSchema → ModelSpec(framework="sklearn") → EvalSpec
→ TrainingPipeline.train() → ModelRegistry.get_model_versions() + promote_model()
→ registry.load_artifact() + pickle.loads() → OnnxBridge.export(Path)
→ InferenceServer(registry).predict(model_name, features_dict)
```

For NLP (M8): TF-IDF features → polars DataFrame → the same pipeline, with `AutoMLEngine` for baseline search.

For RL (M9): the learned reward model IS the training target — `MLPRegressor` via TrainingPipeline as the policy value approximation network.

## Why this pattern matters

The previous approach was "mention TrainingPipeline in the header and add a comment saying 'in production you would use...'". Red-team round 4 caught this as a pedagogical lie — students who completed the exercise believed they had used the engine when they hadn't.

The fix: either deliver the engine or rename the header. We chose to deliver the engine in every capstone and rename the one case (M8/ex_7) where the exercise title ("Transfer Learning with Transformers") didn't match the actual body (linear + naive_bayes via AutoMLEngine).

## Reference implementations

- `modules/ascent07/solutions/ex_8.py` — full 5-engine pipeline (TrainingPipeline + ModelRegistry + OnnxBridge + InferenceServer + ModelVisualizer)
- `modules/ascent07/solutions/ex_7.py` — from-scratch conv2d + engine-layer training
- `modules/ascent08/solutions/ex_7.py` — TF-IDF + AutoMLEngine search
- `modules/ascent08/solutions/ex_8.py` — NLP capstone with OnnxBridge real export
- `modules/ascent09/solutions/ex_6.py` — reward model via TrainingPipeline

## Codified in

- `rules/exercise-standards.md` MUST Rule 1 (header/body consistency)
- `agents/education/exercise-designer.md` Engine-First Retrofit Guidance section
- `skills/project/ml-quick-reference.md` updated API patterns
