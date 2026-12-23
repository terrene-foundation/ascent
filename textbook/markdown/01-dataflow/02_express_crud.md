# Chapter 2: Express CRUD

## Overview

The Express API (`db.express`) is the fastest way to perform single-record Create, Read, Update, and Delete operations in DataFlow. Instead of building workflows for simple operations, Express provides direct async methods that bypass graph construction entirely -- roughly 23x faster than the workflow equivalent. This chapter teaches you the Express operations: create, read, update, delete, list and count. It also shows how to check that they really worked.

## Prerequisites

- Python 3.11+ installed
- Kailash DataFlow installed (`pip install kailash-dataflow`)
- Completed Chapter 1 (model definition and initialization)

## Concepts

### Concept 1: The Express API

Express is DataFlow's convenience layer for straightforward CRUD. It lives at `db.express` and provides async methods that operate on a single model at a time. Every method takes the model name as a string. What you get back depends on the method: `create()`, `read()` and `update()` return a dictionary, `list()` a list of dictionaries, `count()` a number, and `delete()` `True` or `False`.

- **What**: A set of async methods for direct database operations without workflow overhead
- **Why**: Building a full workflow graph for a single insert or read is wasteful -- Express gives you the same result with a direct function call
- **How**: `db.express` runs the database operation for your model directly. It does not build a workflow graph or start a workflow runtime
- **When**: Use Express for all single-record or simple list operations. Switch to WorkflowBuilder only when you need multi-step pipelines with branching or transformations

### Concept 2: IDs

There are two ways to handle ids:

- Declare `id: str` in the model and give every record an id yourself. Do not forget it: without an id, the record is still saved, but its id is `None`, and you cannot read it by id later.
- Declare no `id` field. Then the database assigns 1, 2, 3 and so on. On SQLite, `create()` does not return this number. List the records to see it.

### Concept 3: Default Values

If you omit `done` from the create dict and the model declares `done: bool = False`, the saved record has `done = False`. On SQLite, `create()` returns only the values you passed in, so read the record to see the defaults. SQLite has no true/false type: it returns `0` and `1`.

### Concept 4: Check What Really Happened

Some Express calls look successful when they are not:

- On SQLite, `create()` does not raise an error if the id is already used. It returns a dictionary with `"success": False` and an `"error"` text.
- On SQLite, `update()` returns `"updated": True` even if no record has this id. Look at `"rows_affected"`: 0 means that nothing changed.
- `delete()` returns `True` on SQLite even if no record has this id. If it matters, read the record first.
- `list()` can return old rows after a change, because DataFlow remembers query results (a cache). Create the database object with `cache_enabled=False` to switch the cache off.

Other problems do raise an exception. Examples are a wrong model name, or a value that fails a validator ([Chapter 5](05_validators.md)). So check the result **and** be ready to handle exceptions.

```mermaid
flowchart TD
    A[Caller] --> B{Operation type}
    B -->|Single record CRUD| C[db.express.create / read / update]
    B -->|Multi-step pipeline| D[WorkflowBuilder]
    C --> E[Direct connection pool]
    D --> F[Build graph]
    F --> G[Instantiate nodes]
    G --> H[Runtime execute]
    H --> E
    E --> I[(Database)]
```

### Key API

| Method             | Parameters                                   | Returns          | Description                 |
| ------------------ | -------------------------------------------- | ---------------- | --------------------------- |
| `express.create()` | `model_name: str`, `data: dict`              | `dict`           | Insert a record. Check for `"success": False` |
| `express.read()`   | `model_name: str`, `id: str`                 | `dict` or `None` | Fetch a single record by ID |
| `express.update()` | `model_name: str`, `id: str`, `fields: dict` | `dict`           | Modify fields. Check `"rows_affected"`      |
| `express.delete()` | `model_name: str`, `id: str`                 | `bool`           | Remove a record. `True` is no proof on SQLite |
| `express.list()`   | `model_name: str`, `order_by: list = None`   | `list[dict]`     | Fetch up to 100 records (change with `limit`) |
| `express.count()`  | `model_name: str`                            | `int`            | Count total records         |

## Code Walkthrough

```python
# (Do not add "from __future__ import annotations" here: DataFlow needs the
# real field types. See 01_dataflow_model.py.)

import asyncio
import os
import tempfile

from dataflow import DataFlow

# -- Setup -------------------------------------------------------------------

tmp_dir = tempfile.TemporaryDirectory()
db_path = os.path.join(tmp_dir.name, "textbook_dataflow_02.db")
# DataFlow normally remembers query results (a cache). In this version,
# list() can then return old rows after a change. cache_enabled=False
# switches the cache off, so every query reads the real data.
db = DataFlow(database_url=f"sqlite:///{db_path}", cache_enabled=False)

# There are two ways to handle ids:
#   - Declare "id: str" (Task below) and give every record an id yourself.
#     Use readable ids such as "task-1", or str(uuid.uuid4()) in a real app.
#     Do not forget it: without an id, the record is still saved, with id None.
#   - Declare no id field (Note below) and the database assigns 1, 2, 3...
# Section 8 shows both cases.

@db.model
class Task:
    id: str
    title: str
    description: str
    priority: int
    done: bool = False

@db.model
class Note:
    text: str

async def main():
    await db.initialize()

    # -- 1. CREATE -- insert a new record ------------------------------------
    # express.create(model_name, data_dict) saves the record and returns
    # the values you passed in. On SQLite the return value does not include
    # defaults, so read the record back when you need every field.

    task1 = await db.express.create(
        "Task",
        {
            "id": "task-1",
            "title": "Learn DataFlow",
            "description": "Complete the textbook tutorial",
            "priority": 1,
        },
    )

    assert task1["id"] == "task-1"
    assert task1["title"] == "Learn DataFlow"
    print(f"Created: {task1}")

    # Create more records
    task2 = await db.express.create(
        "Task",
        {
            "id": "task-2",
            "title": "Build ML Pipeline",
            "description": "Use TrainingPipeline engine",
            "priority": 2,
        },
    )
    task3 = await db.express.create(
        "Task",
        {
            "id": "task-3",
            "title": "Deploy with Nexus",
            "description": "Multi-channel deployment",
            "priority": 3,
        },
    )

    # -- 2. READ -- fetch a single record by id ------------------------------
    # express.read(model_name, id) returns the record or None.

    fetched = await db.express.read("Task", task1["id"])

    assert fetched is not None, "Record found by id"
    assert fetched["title"] == "Learn DataFlow"
    assert fetched["id"] == task1["id"]

    # SQLite has no true/false type. It stores False as 0 and True as 1.
    assert fetched["done"] == 0, "Default value (False) applied"
    print(f"Read: {fetched}")

    # -- 3. UPDATE -- modify an existing record ------------------------------
    # express.update(model_name, id, fields_dict) changes only these fields.
    # It returns a short report, not the record. "rows_affected" tells you
    # how many records changed. Do not rely on "updated": it can be
    # True when nothing changed.

    updated = await db.express.update(
        "Task",
        task1["id"],
        {"done": True, "priority": 0},
    )

    assert updated["rows_affected"] == 1, "One record changed"
    print(f"Updated: {updated}")

    # Verify the update persisted
    refetched = await db.express.read("Task", task1["id"])
    assert refetched["done"] == 1, "Field updated (True is stored as 1)"
    assert refetched["priority"] == 0, "Priority updated"
    assert refetched["title"] == "Learn DataFlow", "Other fields unchanged"

    # Updating a record that does not exist is not an error
    nothing = await db.express.update("Task", "no-such-task", {"priority": 0})
    assert nothing["rows_affected"] == 0, "Nothing changed"
    assert nothing["updated"] is True, "So do not trust this value"

    # -- 4. DELETE -- remove a record ----------------------------------------
    # express.delete(model_name, id) returns True on success.
    # On SQLite it also returns True when no record has that id, so True does
    # not prove that anything was deleted. If that matters, read the record
    # first. After a delete, read() returns None.

    deleted = await db.express.delete("Task", task3["id"])
    assert deleted is True, "Delete returns True"

    # Verify deletion
    gone = await db.express.read("Task", task3["id"])
    assert gone is None, "Deleted record returns None on read"

    assert await db.express.delete("Task", "no-such-task") is True, "Still True"

    # -- 5. LIST -- fetch multiple records -----------------------------------
    # express.list(model_name) returns up to 100 records by default.
    # Supports filter, order_by, limit, offset.

    all_tasks = await db.express.list("Task")
    assert len(all_tasks) == 2, "Two tasks remain after delete"

    # List with ordering. Pass field names in a list.
    ordered = await db.express.list("Task", order_by=["priority"])
    assert [t["id"] for t in ordered] == ["task-1", "task-2"]
    print(f"Listed {len(ordered)} tasks")

    # -- 6. COUNT -- count records -------------------------------------------

    count = await db.express.count("Task")
    assert count == 2, "Two records in total"

    # -- 7. Edge case: create() can fail without an exception ----------------
    # The id "task-1" is already used, so this record cannot be saved.
    # In this case create() does not raise. It returns "success": False and
    # an "error" text. Check for this, or you may lose data without noticing.

    duplicate = await db.express.create(
        "Task",
        {"id": "task-1", "title": "Again", "description": "Same id", "priority": 1},
    )
    assert duplicate["success"] is False
    assert "UNIQUE constraint failed" in duplicate["error"]
    assert await db.express.count("Task") == 2, "Nothing was added"

    # Other problems do raise an exception, for example a wrong model name.
    # So handle both: the returned "success" value and exceptions.
    try:
        await db.express.create("Tsk", {"id": "task-9"})
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "TskCreateNode not found" in str(e)

    # -- 8. Edge case: leaving the id out ------------------------------------
    # Task declares "id: str". Nothing stops you from leaving the id out,
    # but the saved record has no id, so you cannot read it by id later.

    await db.express.create(
        "Task", {"title": "No id", "description": "Oops", "priority": 9}
    )
    no_id = await db.express.list("Task", filter={"title": "No id"})
    assert no_id[0]["id"] is None, "Saved without an id"

    # Note declares no id field, so the database assigns a number.
    # create() does not return that number on SQLite. List to see it.
    await db.express.create("Note", {"text": "First note"})
    notes = await db.express.list("Note")
    assert notes[0]["id"] == 1, "Id assigned by the database"
    print(f"Task without an id: {no_id[0]['id']}, first Note id: {notes[0]['id']}")

    # -- 9. Edge case: old rows from the cache -------------------------------
    # With the default settings, a list() after a change can be out of date.

    cached_db = DataFlow(database_url=f"sqlite:///{db_path}")

    @cached_db.model
    class Tag:
        id: str

    await cached_db.express.create("Tag", {"id": "red"})
    assert len(await cached_db.express.list("Tag")) == 1
    await cached_db.express.create("Tag", {"id": "blue"})
    stale = await cached_db.express.list("Tag")
    assert len(stale) == 1, "Two tags are saved, but list() still shows one"
    print("With the cache on, list() returned old rows")
    await cached_db.close_async()

    # -- Cleanup -------------------------------------------------------------
    await db.close_async()

asyncio.run(main())

tmp_dir.cleanup()

print("PASS: 01-dataflow/02_express_crud")
```

### Step-by-Step Explanation

1. **Setup**: Define a `Task` model with an `id` that you choose yourself. `done` has a default of `False`, making it optional during creation.

2. **CREATE**: `await db.express.create("Task", {...})` inserts a record and returns the values you passed in, plus `rows_affected`. (`await` works inside an `async def` function, as here, or directly in a Jupyter cell.)

3. **READ**: `await db.express.read("Task", id)` fetches a single record by its ID. Returns `None` if the record does not exist -- no exception is raised for missing records.

4. **UPDATE**: `await db.express.update("Task", id, {...})` modifies specific fields on an existing record. Only the fields you pass are changed; other fields remain untouched. It returns a short report, not the record. Check that `rows_affected` is 1, and read the record if you need it.

5. **DELETE**: `await db.express.delete("Task", id)` removes a record and returns `True`. On SQLite it also returns `True` when no record has this id. A subsequent `read()` for the same ID returns `None`.

6. **LIST**: `await db.express.list("Task")` returns up to 100 records as a list of dictionaries. `order_by=["priority"]` sorts them. Pass a list: a plain string does not sort.

7. **COUNT**: `await db.express.count("Task")` returns the total number of records without fetching them -- useful for pagination calculations.

8. **Edge cases**: The id `task-1` is already used, so the second `create()` fails, but only its return value says so. A wrong model name does raise an exception. Then a task without an id is saved with `id` `None`. At the end, a second database object with the default settings shows how the cache makes `list()` return old rows.

## Common Mistakes

| Mistake                                    | Correct Pattern                                     | Why                                                                                         |
| ------------------------------------------ | --------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Using WorkflowBuilder for simple CRUD      | Use `db.express.create()` instead                   | Express is ~23x faster because it bypasses graph construction and runtime overhead.         |
| Forgetting `await` on Express methods      | `task = await db.express.create("Task", {...})`     | All Express methods are async. Without `await`, you get a coroutine object, not the result. |
| Checking `if fetched` instead of `is None` | `if fetched is not None:`                           | An empty dict `{}` is falsy in Python. Always use `is None` to check for missing records.   |
| Passing nested dicts to create             | `{"name": "test"}` not `{"data": {"name": "test"}}` | Express expects flat field dictionaries, not nested payloads.                               |
| Assuming `create()` worked                 | Check that `result.get("success")` is not `False`   | A duplicate id raises no error on SQLite. Other problems raise an exception.                                             |
| Passing `order_by="priority"`              | `order_by=["priority"]`                             | A plain string is ignored without an error. Use a list.                                     |

## Exercises

1. Create a `Contact` model with `id: str`, `name: str`, `email: str`, and `favorite: bool = False`. Write a script that creates three contacts, updates one to be a favorite, deletes another, and lists the remaining contacts with their count.
2. What does `express.read()` return when you pass an ID that was never created? What about an ID that was created and then deleted? Verify both cases.
3. Create 10 records with sequential priority values. Use `express.list()` with `order_by=["priority"]` and verify the results are sorted correctly.

## Key Takeaways

- `db.express` is the go-to API for single-record CRUD -- fast, simple, and async
- Give every record an `id`, or declare no `id` field and let the database assign one
- `create()` can fail in two ways: it returns `"success": False`, or it raises an exception. Handle both
- `read()` returns `None` for missing records (no exceptions)
- `update()` modifies only the fields you pass; check `rows_affected`
- `delete()` returning `True` does not prove that a record was deleted
- `cache_enabled=False` makes every query read the real data
- `list()` and `count()` cover basic queries
- Always use Express for simple CRUD; reserve WorkflowBuilder for multi-step pipelines

## Next Chapter

[Chapter 3: List with Filters](03_list_filters.md) -- Query records using filters, ordering, pagination with limit and offset, and combined query parameters.
