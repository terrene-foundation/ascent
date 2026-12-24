# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Ask the questions of a module quiz and count the score.

Do not run this file. Run the quiz of a module:

    uv run python modules/assessment/quizzes/quiz_ascent01.py

Every quiz file calls `main(QUIZ)`. This file uses only the standard library.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import textwrap

PASS_PERCENT = 70  # the certificate rule in specs/assessment.md
STOP = "q"


class QuizStopped(Exception):
    """The learner typed q, pressed Ctrl+C, or there is no more input."""


def ask(prompt: str) -> str:
    """Return one line of input that is not empty."""
    while True:
        try:
            reply = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise QuizStopped from None
        if reply.lower() == STOP:
            raise QuizStopped
        if reply:
            return reply


def ask_letter(prompt: str, letters: str) -> str:
    """Ask until the reply is one of the letters. "b" and "B)" both mean B."""
    while True:
        reply = ask(prompt).upper().rstrip(").")
        if len(reply) == 1 and reply in letters:
            return reply
        print(f"Please type one of these letters: {', '.join(letters)}")


def show(text: str, later_lines: str = "") -> None:
    """Print text without breaking words. Lines that are short enough stay as they are."""
    width = min(shutil.get_terminal_size().columns, 100)
    for line in text.split("\n"):
        print(
            textwrap.fill(
                line,
                width,
                subsequent_indent=later_lines,
                break_long_words=False,
                break_on_hyphens=False,
            )
        )


def show_question(question: dict, number: int, total: int) -> None:
    print(f"\n{'=' * 60}")
    print(f"Question {number} of {total}   (Lesson {question['lesson']})")
    print(f"{'=' * 60}\n")
    show(question["question"])
    if question.get("code"):
        print("\n" + textwrap.indent(question["code"], "    "))
    print()
    for option in question.get("options") or []:
        show(f"  {option}", later_lines="     ")


def ask_question(question: dict) -> bool:
    """Ask for the answer, explain it, and return whether it was right."""
    options = question.get("options")
    if options:
        letters = "".join(option[0] for option in options)
        right = ask_letter("\nYour answer: ", letters) == question["answer"]
        print("\nRight." if right else f"\nWrong. The right answer is {question['answer']}.")
        show(question["explanation"])
        return right

    ask("\nYour answer, in your own words: ")
    show(f"\nModel answer: {question['answer']}")
    show(question["explanation"])
    return ask_letter("\nDoes your answer say the same? (Y or N): ", "YN") == "Y"


def show_score(right: int, answered: int, total: int) -> None:
    print(f"\n{'=' * 60}")
    if answered < total:
        print(f"You stopped early. You answered {answered} of {total} questions.")
        print(f"Score so far: {right} right out of {answered}.")
        print(f"To see if you reach {PASS_PERCENT}%, answer all the questions.")
        return
    # Rounded down, so that 69.9% never shows as 70%.
    print(f"Your score: {right} of {total} ({right * 100 // total}%)")
    if right * 100 >= PASS_PERCENT * total:
        print(f"You reached the {PASS_PERCENT}% that you need for the certificate.")
    else:
        print(f"You did not reach the {PASS_PERCENT}% that you need for the certificate.")
        print("Read the lessons of your wrong answers again. Then take the quiz again.")


def take_quiz(quiz: dict) -> None:
    questions = quiz["questions"]
    total = len(questions)
    print(f"{quiz['module']} quiz: {quiz['title']}")
    print(f"{total} questions. You need {PASS_PERCENT}% for the certificate.")
    print("Type your answer and press Enter. To stop early, type q.")
    right = answered = 0
    try:
        for number, question in enumerate(questions, start=1):
            show_question(question, number, total)
            right += ask_question(question)
            answered += 1
    except QuizStopped:
        pass
    show_score(right, answered, total)


def show_answers(quiz: dict) -> None:
    """Print every question with its answer, for instructors."""
    questions = quiz["questions"]
    print(f"{quiz['module']} quiz: {quiz['title']} (with answers)")
    for number, question in enumerate(questions, start=1):
        show_question(question, number, len(questions))
        show(f"\nAnswer: {question['answer']}")
        show(question["explanation"])


def main(quiz: dict) -> None:
    # Windows can use an encoding that has no Greek letters. Notebooks have no `reconfigure`.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=f"Take the {quiz['module']} quiz.")
    parser.add_argument(
        "--answers",
        action="store_true",
        help="for instructors: print all questions with their answers",
    )
    if parser.parse_args().answers:
        show_answers(quiz)
    else:
        take_quiz(quiz)
