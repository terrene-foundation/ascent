# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Every quiz is complete, can be taken, and does not give its answers away.

Run: uv run pytest tests/test_quizzes.py -v
"""

from __future__ import annotations

import os
import runpy
import subprocess
import sys

import pytest

from tests.conftest import MODULES, REPO_ROOT

QUIZZES = REPO_ROOT / "modules" / "assessment" / "quizzes"
RUNNER = runpy.run_path(str(QUIZZES / "_quiz_runner.py"))
TEXT_KEYS = (
    "id",
    "lesson",
    "type",
    "difficulty",
    "question",
    "answer",
    "explanation",
    "learning_outcome",
)
SHORT_ANSWER = {
    "module": "TEST",
    "title": "One short answer",
    "questions": [
        {
            "lesson": "1.1",
            "question": "Why?",
            "answer": "MODEL",
            "explanation": "BECAUSE",
        }
    ],
}


def load_quiz(module: str) -> dict:
    return runpy.run_path(str(QUIZZES / f"quiz_{module}.py"))["QUIZ"]


def run_quiz_file(module: str, *options: str, typed: str = "", encoding: str = "utf-8") -> str:
    """Run the quiz file as a learner does, with `typed` as the input."""
    result = subprocess.run(
        [sys.executable, "-B", str(QUIZZES / f"quiz_{module}.py"), *options],
        input=typed,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": encoding},
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("module", MODULES)
def test_questions_are_complete(module: str) -> None:
    quiz = load_quiz(module)
    assert quiz["module"] == module.upper()
    ids = [question["id"] for question in quiz["questions"]]
    assert ids and len(ids) == len(set(ids))
    for question in quiz["questions"]:
        for key in TEXT_KEYS:
            assert question[key].strip(), f"{question['id']}: {key} is empty"
        if "options" in question:
            starts = [option[:3] for option in question["options"]]
            assert starts == ["A) ", "B) ", "C) ", "D) "], question["id"]
            assert question["answer"] in "ABCD", question["id"]


@pytest.mark.parametrize("module", MODULES)
def test_all_right_answers_give_the_full_score(module: str) -> None:
    questions = load_quiz(module)["questions"]
    typed = "".join(question["answer"] + "\n" for question in questions)
    output = run_quiz_file(module, typed=typed)
    assert f"Your score: {len(questions)} of {len(questions)} (100%)" in output
    assert "You reached the 70%" in output


@pytest.mark.parametrize("module", MODULES)
def test_no_input_shows_no_answer(module: str) -> None:
    output = run_quiz_file(module)
    assert "You answered 0 of" in output
    assert "Question 2 of" not in output
    assert "right answer is" not in output
    assert load_quiz(module)["questions"][0]["explanation"][:30] not in output


def test_input_that_ends_early_gives_the_score_so_far() -> None:
    first, second = load_quiz("ascent01")["questions"][:2]
    wrong = "A" if second["answer"] != "A" else "B"
    # An empty line and a wrong key are asked again and do not count.
    typed = f"\nx\n{first['answer'].lower()}\n{wrong})\n"
    output = run_quiz_file("ascent01", typed=typed)
    assert f"Wrong. The right answer is {second['answer']}." in output
    assert "Score so far: 1 right out of 2." in output
    assert "Your score" not in output


def test_the_answers_option_prints_every_answer() -> None:
    output = run_quiz_file("ascent01", "--answers")
    assert output.count("\nAnswer: ") == len(load_quiz("ascent01")["questions"])


@pytest.mark.parametrize("module", MODULES)
def test_greek_letters_do_not_stop_the_quiz_on_windows(module: str) -> None:
    output = run_quiz_file(module, "--answers", encoding="cp1252")
    assert output.count("\nAnswer: ") == len(load_quiz(module)["questions"])


@pytest.mark.parametrize(
    "right, total, reached", [(7, 10, True), (69, 100, False), (16, 23, False)]
)
def test_the_limit_is_70_percent(
    right: int, total: int, reached: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    RUNNER["show_score"](right, total, total)
    output = capsys.readouterr().out
    assert ("You reached the 70%" in output) is reached
    assert ("(70%)" in output) is reached


@pytest.mark.parametrize(
    "typed, seen, score",
    [
        ([], False, "Score so far: 0 right out of 0."),
        (["my answer"], True, "Score so far: 0 right out of 0."),
        (["my answer", "y"], True, "Your score: 1 of 1 (100%)"),
        (["my answer", "n"], True, "Your score: 0 of 1 (0%)"),
    ],
)
def test_a_short_answer_is_marked_by_the_learner(
    typed: list[str],
    seen: bool,
    score: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    replies = iter(typed)

    def fake_input(prompt: str) -> str:
        try:
            return next(replies)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    RUNNER["take_quiz"](SHORT_ANSWER)
    output = capsys.readouterr().out
    assert ("MODEL" in output) is seen
    assert score in output
