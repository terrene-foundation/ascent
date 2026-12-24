# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Every student exercise can be started and leaves something to write.

These checks read the files and never run them, so they take seconds. They
catch a file that does not parse, one that already shows the whole answer, one
whose code or hints use a name that the student is never given, and one that
imports something that `shared` does not have.
"""
from __future__ import annotations

import ast
import builtins
import io
import re
import symtable
import tokenize
from collections.abc import Collection
from pathlib import Path

import pytest

COURSE = Path(__file__).resolve().parent.parent
MODULES = COURSE / "modules"
EXERCISES = sorted(
    str(path.relative_to(MODULES))
    for path in MODULES.glob("ascent*/local/ex_*.py")
)

# Names that a TODO tells the student to create. Any other name that the file's
# code or hints use, and that the file never creates, is a mistake in the exercise.
TOLD_TO_CREATE: dict[str, dict[str, str]] = {
    "ascent05/local/ex_1.py": {
        "CustomerSegmentAnalysis": "its own TODO says to define this Signature",
        "ChurnPrediction": "its own TODO says to define this Signature",
    },
    "ascent05/local/ex_4.py": {
        "relevant_docs": "the evaluation TODO asks for it by name",
    },
    "ascent05/local/ex_5.py": {
        "profile_dataset": "its own TODO says to register a tool with this name",
        "describe_column": "its own TODO says to register a tool with this name",
        "target_analysis": "its own TODO says to register a tool with this name",
        "list_columns": "its own TODO says to register a tool with this name",
    },
    "ascent05/local/ex_7.py": {
        "agent_results": "the fan-out TODO asks for it by name",
        "wall_clock": "the fan-out TODO asks for it by name",
    },
    "ascent05/local/ex_8.py": {
        "answer": "the test TODO says to store each reply as this",
    },
    "ascent10/local/ex_2.py": {
        "acc": "its TODO asks for it by name",
        "auc": "its TODO asks for it by name",
        "X_c": "its TODO asks for it by name",
        "y_c": "its TODO asks for it by name",
    },
    "ascent10/local/ex_7.py": {
        "model_data": "its TODO asks for it by name",
    },
}

BLANK = "____"
ALWAYS_THERE = {*dir(builtins), "__file__", "__name__", "__doc__", BLANK}


def comments(source: str) -> list[tuple[int, str]]:
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [(t.start[0], t.string) for t in tokens if t.type == tokenize.COMMENT]


def has_blank(source: str) -> bool:
    """A blank can stand for a value (x = ____) or for a method name (x.____())."""
    nodes = ast.walk(ast.parse(source))
    return any(BLANK in (getattr(n, "id", None), getattr(n, "attr", None)) for n in nodes)


def scopes(table: symtable.SymbolTable) -> list[symtable.SymbolTable]:
    return [table, *(s for child in table.get_children() for s in scopes(child))]


def names_in(source: str) -> tuple[set[str], set[str]]:
    """The names a file creates for the whole file, and those it reads from there."""
    top, *inner = scopes(symtable.symtable(source, "exercise", "exec"))
    created, read = set(), set()
    for symbol in top.get_symbols():
        if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace():
            created.add(symbol.get_name())
        if symbol.is_referenced():
            read.add(symbol.get_name())
    for scope in inner:
        for symbol in scope.get_symbols():
            if symbol.is_global():
                (created if symbol.is_assigned() else read).add(symbol.get_name())
    return created, read


def missing_names(student: str, solution: str, told: Collection[str] = ()) -> list[str]:
    """Names that the student needs, was not given and was not told to create."""
    created, read = names_in(student)
    text = "\n".join(line for _, line in comments(student))
    text = re.sub(r"([\"'])\w+\1", "", text)  # a quoted word is not a name

    # A hint such as "rng.choice(...)" or "use X_mean" needs a name that the solution
    # creates, unless the hint itself sets it. A plain word such as "loss" may be
    # ordinary English, so only names with a capital or an underscore count.
    in_hints = set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)\.\w+\(", text))
    in_hints |= {w for w in re.findall(r"\w{2,}", text) if "_" in w or w != w.lower()}
    for names in re.findall(r"((?:\w+, )*\w+) =", text):
        in_hints -= set(names.split(", "))
    needed = read | (in_hints & names_in(solution)[0])
    return sorted(needed - created - ALWAYS_THERE - set(told))


def out_of_date(student: str, told: Collection[str]) -> list[str]:
    """Names in TOLD_TO_CREATE that the file now creates, or no longer mentions."""
    created, _ = names_in(student)
    text = "\n".join(line for _, line in comments(student))
    return [name for name in told if name in created or not re.search(rf"\b{name}\b", text)]


def not_in_shared(source: str) -> list[str]:
    """Imports from ``shared`` that name a file or an object that does not exist."""
    missing = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            wanted = [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            wanted = [(node.module, alias.name) for alias in node.names]
        else:
            continue
        for module, name in wanted:
            if module.split(".")[0] != "shared":
                continue
            folder = COURSE.joinpath(*module.split("."))
            file = folder / "__init__.py" if folder.is_dir() else folder.with_suffix(".py")
            if not file.exists():
                missing.append(module)
            elif name and name != "*" and not (
                name in names_in(file.read_text(encoding="utf-8"))[0]
                or (folder / f"{name}.py").exists()
                or (folder / name).is_dir()
            ):
                missing.append(f"{module}.{name}")
    return missing


@pytest.mark.parametrize("exercise", EXERCISES)
def test_exercise_can_be_started_and_has_something_to_write(exercise: str) -> None:
    student = (MODULES / exercise).read_text(encoding="utf-8")
    solution = (MODULES / exercise.replace("/local/", "/solutions/")).read_text(encoding="utf-8")
    ast.parse(student)
    assert has_blank(student), "a student file needs at least one blank (____)"
    told = TOLD_TO_CREATE.get(exercise, {})
    missing = missing_names(student, solution, told)
    assert not missing, f"not given to the student: {', '.join(missing)}"
    old = out_of_date(student, told)
    assert not old, f"remove from TOLD_TO_CREATE, or fix the TODO: {', '.join(old)}"
    absent = not_in_shared(student)
    assert not absent, f"not in shared/: {', '.join(absent)}"


def test_told_to_create_lists_only_real_exercises() -> None:
    assert set(TOLD_TO_CREATE) <= set(EXERCISES)
