# Assessment Design

## Goals

Assessments verify that students can apply Kailash SDK patterns to real ML engineering problems — not that they can recall facts or pass AI-generated code.

## Two Assessment Tiers

### Exercise-level (continuous)

Students check their own exercises: they run the filled-in file and compare its output with the output of the solution. No test does this for them. `tests/test_solutions.py` runs only the files in `solutions/`, to show that every exercise can be solved. A student's exercise "passes" when their filled-in `local/ex_N.py` executes end-to-end and produces outputs matching the solution shape (exact values are NOT asserted — too brittle with real data).

### Module-level (certification gate)

Each of the 10 modules has a quiz (`modules/assessment/quizzes/quiz_ascentNN.py`) that asks multiple-choice and short-answer questions gated on that module's learning outcomes. Module quiz scores feed the certificate decision.

To take a quiz, a student runs its file, for example `uv run python modules/assessment/quizzes/quiz_ascent01.py`. It asks one question at a time, explains each answer, and shows the score and whether it reaches 70%; with `--answers` it prints the answer key for instructors.

## AI-Resilient Assessment

Per `.claude/rules/domain-integrity.md`, every quiz question MUST require at least one of:

1. **Context-specific application** — use the student's own exercise outputs from the current module, not generic examples
2. **Process documentation** — show the reasoning journey (DataExplorer output → feature decision → model choice)
3. **Code debugging** — find and fix a real SDK error (missing `.build()`, wrong import path, incorrect parameter order)
4. **Architecture decisions** — "which two frameworks would you combine for X, and why?"
5. **Output interpretation** — "what does this DriftMonitor alert mean for your production model?"

### BLOCKED Question Patterns

- Pure recall questions ("What does PSI stand for?")
- Answers a language model could generate without running the code
- Generic ML theory questions instead of Kailash SDK patterns
- Grading on code syntax alone (assess the decision behind the code)

## Quiz-to-Module Alignment

Every quiz question MUST map to a specific module learning outcome declared in the matching `module-ascentNN.md` spec file. If a quiz question doesn't test a stated outcome, either the question or the outcome needs revision. There is no "floating" quiz content.

## Capstones

Each module ends with a capstone exercise (ex_8) that integrates the module's prior 7 exercises. Capstones are assessed against an **integration rubric**:

- **Correctness**: does it run end-to-end on the live dataset?
- **Framework discipline**: are Kailash engines used where appropriate, raw libraries only where the SDK gap is documented?
- **Persistence**: are outputs stored in the right place (ModelRegistry, FeatureStore, DataFlow)?
- **Observability**: does the capstone produce the outputs a grader can verify without re-running it?

Capstones for M6 (Foundation cert) and M10 (Advanced cert) carry extra weight — they also exercise the feature-engineering spectrum narrative and the governance envelope.

## Certificate Gates

### Foundation Certificate (M1-M6)

Awarded on:

- Completion of all 48 exercises in M1-M6 (running solutions on live data)
- Passing module quizzes M1-M6 (≥70% each)
- Completing the M6.8 capstone with all four rubric dimensions met

### Advanced Certificate (M7-M10)

Awarded on:

- Prior Foundation Certificate
- Completion of all 32 exercises in M7-M10
- Passing module quizzes M7-M10 (≥70% each)
- Completing the M10.8 capstone with all four rubric dimensions met, including a full PACT governance envelope

## Quiz File Structure

Quiz files live at `modules/assessment/quizzes/quiz_ascentNN.py`. Each file has a dict `QUIZ` with the questions:

```python
QUIZ = {
    "module": "ASCENT09",
    "title": "...",
    "questions": [
        {
            "id": "9.1.3",
            "lesson": "9.1",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": "...",
            "code": "...",  # only if the question shows code
            "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
            "answer": "C",
            "explanation": "...",
            "learning_outcome": "Merge a LoRA adapter with the correct scaling",
        },
        ...
    ],
}
```

Run as a script, each file passes `QUIZ` to `_quiz_runner.py` in the same folder, which asks the questions and counts the score. A question without `options` is a short-answer question: the runner shows `answer` as the model answer, and the student marks their own answer.

`quiz-designer` is the authoring agent (lives in `.claude/agents/education/quiz-designer.md`).

## Anti-Gaming

Because modern LLMs can answer most textbook questions without running code, ASCENT quizzes are anchored in the student's own exercise artefacts. Example: "In your M4.1 clustering exercise, which value of `k` did `AutoMLEngine` choose, and what was the silhouette score?" — the question cannot be answered without having run the exercise, and the answer depends on the student's actual run.

This is the "context-specific application" design criterion above, operationalised.

## Verification

`tests/test_quizzes.py` checks the structure of every quiz and plays each one. `tests/test_consistency.py` checks that every exercise exists on disk in the three formats.
