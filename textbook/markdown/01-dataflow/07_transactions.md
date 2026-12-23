# Chapter 7: Transaction Management

## Overview

When multiple database operations must succeed or fail as a unit, you need **transactions**. If everything inside the transaction succeeds, all changes are saved. If an exception occurs, all of them are undone. This chapter teaches you how to run a safe transfer on a DataFlow database, how to check that every step really changed something, and how to undo only part of a transaction.

## Prerequisites

- Python 3.11+ installed
- Kailash DataFlow installed (`pip install kailash-dataflow`)
- Completed Chapters 1-4 (model definition and CRUD)
- Read [Core Chapter 10: ConnectionManager](../00-core/10_connection_manager.md)

## Concepts

### Concept 1: Which Tool to Use

DataFlow has a `TransactionManager` at `db.transactions`. Be careful with it in this version:

- It does not work with SQLite. `begin()` raises `RuntimeError`.
- On PostgreSQL, calls to `db.express` inside the block do **not** join the transaction. A rollback does not undo them.

So this chapter opens a `ConnectionManager` on the same database and uses its `transaction()`. It works with SQLite and PostgreSQL.

- **What**: `async with conn.transaction() as tx:` runs several SQL statements as one unit
- **Why**: Without a transaction, a failure halfway through (for example, after debiting one account but before crediting the other) leaves the data wrong
- **How**: When the block ends normally, the changes are saved (commit). When an exception leaves the block, they are undone (rollback), and the exception continues
- **When**: Use a transaction whenever two or more changes must succeed or fail together: transfers, orders, stock updates

### Concept 2: Check the Row Count

An `UPDATE` that matches no row is **not** an error for the database. If the recipient of a transfer does not exist, the credit changes nothing, the transaction still commits, and the sender's money is gone. After every `UPDATE`, check that it changed exactly one row, and raise an exception if it did not. The exception causes the rollback.

On SQLite, `tx.execute()` returns a cursor with a `rowcount`. On PostgreSQL it returns text such as `"UPDATE 1"`, so compare with that instead.

### Concept 3: Isolation

The isolation level sets how much a transaction is affected by others that run at the same time. `transaction()` has no setting for it. SQLite allows one writer at a time, which is the strictest level. PostgreSQL uses its default, `READ COMMITTED`.

Do not read a balance first and change it later: another transaction may change it in between. The example checks the balance and changes it in one `UPDATE` (`... AND balance >= ?`).

### Concept 4: Savepoints

A savepoint marks a place inside a transaction that you can return to. Changes made before it are kept. Use a savepoint instead of opening a second transaction inside the first. SQLite refuses a nested transaction with an error.

### Key API

| Method / Property                      | Returns               | Description                                                       |
| -------------------------------------- | --------------------- | ----------------------------------------------------------------- |
| `ConnectionManager(url)`               | `ConnectionManager`   | Open a second connection to the same database                     |
| `await conn.initialize()`              | `None`                | Connect. Call it before anything else                             |
| `conn.transaction()`                   | async context manager | Yields `tx`. Commit on a normal exit, rollback on an exception    |
| `await tx.execute(sql, *values)`       | cursor or `str`       | Run one statement in the transaction. Use `?` for each value      |
| `await tx.fetchone(sql, *values)`      | `dict` or `None`      | Read one row in the transaction                                   |
| `tx.execute("SAVEPOINT name")`         | --                    | Mark a place to return to                                         |
| `tx.execute("ROLLBACK TO SAVEPOINT name")` | --                | Undo everything after that place                                  |
| `await conn.close()`                   | `None`                | Close the connection                                              |

## Code Walkthrough

```python
# (Do not add "from __future__ import annotations" here: DataFlow needs the
# real field types. See 01_dataflow_model.py.)

import asyncio
import os
import tempfile

from dataflow import DataFlow
from dataflow.features.transactions import TransactionManager
from kailash.db import ConnectionManager

# -- Setup -------------------------------------------------------------------
# A transaction does not clear DataFlow's cache of query results. With
# cache_enabled=False, we always read the real balances.

tmp_dir = tempfile.TemporaryDirectory()
db_url = f"sqlite:///{os.path.join(tmp_dir.name, 'textbook_dataflow_07.db')}"
db = DataFlow(database_url=db_url, cache_enabled=False)

@db.model
class Account:
    id: str
    owner: str
    balance: float
    currency: str = "SGD"

async def balance(account_id: str) -> float:
    """Read a balance from the database."""
    return (await db.express.read("Account", account_id))["balance"]

# DataFlow names the table for Account "accounts". Each "?" stands for a
# value. Never paste values into the SQL text yourself.

DEBIT = "UPDATE accounts SET balance = balance - ? WHERE id = ? AND balance >= ?"
CREDIT = "UPDATE accounts SET balance = balance + ? WHERE id = ?"

async def change_one(tx, problem: str, sql: str, *values) -> None:
    """Run an UPDATE and raise ValueError unless it changed exactly one row.

    An UPDATE that matches no row is not an error for the database. Without
    this check, a transfer to an account that does not exist would take the
    sender's money and still commit.
    """
    # On SQLite, tx.execute() returns a cursor; rowcount is the number of
    # rows changed. (PostgreSQL returns text such as "UPDATE 1" instead.)
    cursor = await tx.execute(sql, *values)
    if cursor.rowcount != 1:
        raise ValueError(problem)

async def transfer(
    conn: ConnectionManager, source: str, target: str, amount: float
) -> None:
    """Move money between two accounts, or change nothing at all."""
    # A negative amount would move money the wrong way
    if not amount > 0:
        raise ValueError("Amount must be positive")

    async with conn.transaction() as tx:
        await change_one(
            tx, "Insufficient funds or unknown sender", DEBIT, amount, source, amount
        )
        await change_one(tx, "Unknown recipient", CREDIT, amount, target)

async def assert_rejected(
    conn: ConnectionManager, source: str, target: str, amount: float, reason: str
) -> None:
    """Check that a transfer fails for this reason and changes no balance."""
    before = (await balance("alice"), await balance("bob"))
    message = "no error"
    try:
        await transfer(conn, source, target, amount)
    except ValueError as e:
        message = str(e)
    after = (await balance("alice"), await balance("bob"))
    assert after == before, "A balance changed"
    assert message == reason

async def main():
    await db.initialize()

    # Seed data
    for account_id, owner, amount in [
        ("alice", "Alice", 1000.0),
        ("bob", "Bob", 500.0),
    ]:
        await db.express.create(
            "Account", {"id": account_id, "owner": owner, "balance": amount}
        )

    # -- 1. CHOOSE the right tool --------------------------------------------
    # DataFlow has a TransactionManager at db.transactions. In this version
    # it does not work with SQLite: begin() raises RuntimeError.

    assert isinstance(db.transactions, TransactionManager)
    try:
        async with db.transactions.begin():
            pass
        assert False, "Should have raised RuntimeError"
    except RuntimeError as e:
        assert "no database connection available" in str(e)
        print("db.transactions does not work with SQLite")

    # Also be careful with it on PostgreSQL. In this version, calls to
    # db.express do NOT join the transaction, so a rollback does not undo
    # them. Instead, open a ConnectionManager on the same database. Its
    # transaction() works with SQLite and PostgreSQL.

    conn = ConnectionManager(db_url)
    await conn.initialize()

    # -- 2. COMMIT -- all changes are saved together -------------------------
    # Run every change through tx.execute(). Do not call db.express or
    # conn.execute() inside the block: they are not part of the
    # transaction.

    async with conn.transaction() as tx:
        await change_one(tx, "Debit failed", DEBIT, 200.0, "alice", 200.0)
        await change_one(tx, "Credit failed", CREDIT, 200.0, "bob")

    # The block ended normally, so both changes were saved
    assert await balance("alice") == 800.0
    assert await balance("bob") == 700.0
    print("Committed: alice=800.0, bob=700.0")

    # -- 3. ROLLBACK -- an exception undoes everything -----------------------
    # If an exception leaves the block, the database undoes every change
    # made in it. The exception then continues, so you can handle it.

    # Alice is debited first, but "carol" has no account. The credit changes
    # no row, so transfer() raises, and Alice gets her money back.
    await assert_rejected(conn, "alice", "carol", 25.0, "Unknown recipient")

    # Alice does not have this much money
    await assert_rejected(
        conn, "alice", "bob", 9999.0, "Insufficient funds or unknown sender"
    )

    # These are refused before a transaction starts
    await assert_rejected(conn, "alice", "bob", 0.0, "Amount must be positive")
    await assert_rejected(conn, "alice", "bob", -50.0, "Amount must be positive")

    assert await balance("alice") == 800.0
    assert await balance("bob") == 700.0
    print("Rolled back: no balance changed")

    # -- 4. ISOLATION -- other transactions at the same time -----------------
    # The isolation level sets how much a transaction is affected by others
    # that run at the same time. transaction() has no setting for it:
    #   - SQLite allows one writer at a time, which is the strictest level
    #   - PostgreSQL uses its default, "READ COMMITTED"
    # Our DEBIT checks the balance and changes it in one UPDATE. So two
    # transfers at the same time cannot both spend the same money.

    # -- 5. SAVEPOINT -- undo part of a transaction --------------------------
    # A savepoint marks a place you can return to. Changes made before the
    # savepoint are kept.

    async with conn.transaction() as tx:
        await change_one(tx, "Credit failed", CREDIT, 50.0, "alice")

        await tx.execute("SAVEPOINT before_bonus")
        await change_one(tx, "Credit failed", CREDIT, 1_000_000.0, "bob")  # a mistake
        await tx.execute("ROLLBACK TO SAVEPOINT before_bonus")

        await change_one(tx, "Credit failed", CREDIT, 25.0, "bob")

    assert await balance("alice") == 850.0, "Change before the savepoint is kept"
    assert await balance("bob") == 725.0, "Only the correct bonus is saved"
    print("Savepoint: the mistake was undone, the rest was committed")

    # -- 6. Edge case: a transaction inside a transaction --------------------
    # Do not open a second transaction() inside the first. SQLite refuses
    # it. The error leaves the outer block too, so everything is undone.

    try:
        async with conn.transaction() as outer:
            await change_one(outer, "Credit failed", CREDIT, 1.0, "alice")
            async with conn.transaction():
                pass
        assert False, "Should have raised OperationalError"
    except Exception as e:
        assert type(e).__name__ == "OperationalError"
        assert "within a transaction" in str(e)

    assert await balance("alice") == 850.0, "The outer change was undone"
    print("Nested transaction refused: use a savepoint instead")

    # -- Cleanup -------------------------------------------------------------
    await conn.close()
    await db.close_async()

asyncio.run(main())

tmp_dir.cleanup()

print("PASS: 01-dataflow/07_transactions")
```

### Step-by-Step Explanation

1. **Setup**: `cache_enabled=False` makes DataFlow read the real balances. A transaction does not clear DataFlow's cache of query results.

2. **`change_one()`**: Runs one `UPDATE` and raises `ValueError` unless it changed exactly one row. Every change in this chapter goes through it.

3. **`transfer()`**: Refuses an amount that is not positive, because a negative amount would move money the wrong way. Then it debits and credits inside one transaction. (`await` and `async with` work inside an `async def` function, as here, or directly in a Jupyter cell.)

4. **`db.transactions`**: The example shows that `begin()` raises `RuntimeError` on SQLite.

5. **Commit**: Both updates succeed, so both are saved when the block ends.

6. **Rollback**: Alice is debited first, but "carol" has no account. The credit changes no row, `change_one()` raises, and Alice gets her money back. `assert_rejected()` checks that no balance changed.

7. **Savepoint**: The mistaken bonus of one million is undone. The changes before and after it are saved.

8. **Nested transaction**: SQLite refuses it. The error also leaves the outer block, so the outer change is undone too.

## Common Mistakes

| Mistake                                              | Correct Pattern                                  | Why                                                                                    |
| ---------------------------------------------------- | ------------------------------------------------ | -------------------------------------------------------------------------------------- |
| Not checking the row count after an `UPDATE`         | Raise an error unless exactly one row changed    | A wrong account id changes nothing and raises nothing. The money disappears            |
| Calling `db.express` or `conn.execute()` in the block | Use `tx.execute()` for every change             | They are not part of the transaction. On SQLite they can also block or save it early   |
| Catching the exception inside the block              | Put `try/except` around the `async with` block   | If the exception does not leave the block, the changes are saved                       |
| Pasting values into the SQL text                     | Write `?` and pass the values separately         | A value from a user could change the meaning of the SQL (SQL injection)                |

## Exercises

1. Add a third account and write a transfer that takes 10 from two senders and gives 20 to one recipient. Verify that nothing changes if one sender has too little money.
2. Remove the row count check from `change_one()` and run the script. Which assertion fails, and what happened to Alice's money? Put the check back.
3. Use a savepoint to try a bonus payment, undo it, and still save the transfer that came before it.

## Key Takeaways

- A transaction saves all of its changes, or none of them
- An `UPDATE` that matches no row is not an error: always check the row count
- An exception must leave the block to cause a rollback
- In this version, use `ConnectionManager.transaction()`: `db.transactions` does not work with SQLite, and `db.express` calls do not join it
- Use a savepoint to undo part of a transaction; do not nest transactions

## Next Chapter

[Chapter 8: Multi-Tenant Context Switching](08_multi_tenant.md) -- Isolate data across tenants using sync and async context managers with automatic context restoration.
