# Chapter 10: ConnectionManager

## Overview

`ConnectionManager` is the database abstraction layer that underpins all stateful engines in Kailash -- model registries, drift monitors, event stores, and execution history. It provides async database operations with automatic dialect translation, connection pooling, and transaction support across SQLite, PostgreSQL, and MySQL. This chapter covers the full lifecycle: dialect detection, initialization, queries, transactions, index creation, and the infrastructure store ecosystem built on top.

## Prerequisites

- Python 3.11+ installed
- Kailash SDK installed (`pip install kailash`)
- Completed [Chapter 9: Error Handling](09_error_handling.md)
- Basic understanding of Python `asyncio` (async/await)
- Familiarity with SQL (SELECT, INSERT, CREATE TABLE)

## Concepts

### Concept 1: Dialect Detection and Translation

ConnectionManager auto-detects the database type from the connection URL and translates canonical `?` placeholders to the target dialect's format. You write queries once with `?` placeholders, and they work across SQLite (`?`), PostgreSQL (`$1`, `$2`), and MySQL (`%s`).

- **What**: Automatic detection of database type from URL and query placeholder translation
- **Why**: Write-once queries eliminate dialect-specific SQL, making your code portable across databases
- **How**: `detect_dialect("sqlite:///local.db")` returns a dialect object; `dialect.translate_query(sql)` converts placeholders
- **When**: Always -- ConnectionManager handles this transparently on every `execute()` and `fetch()` call

### Concept 2: The Lifecycle (Create, Initialize, Close)

ConnectionManager follows a strict three-phase lifecycle: create the instance with a URL, call `await initialize()` to open the connection pool, and call `await close()` to release resources. Calling `execute()` or `fetch()` before `initialize()` raises `RuntimeError`.

- **What**: A mandatory initialization step before any database operations
- **Why**: Separating creation from initialization allows configuration before pool creation
- **How**: `initialize()` opens the connection pool; `close()` releases all connections
- **When**: Always call `initialize()` before queries and `close()` when done. Double-close is safe (no-op)

### Concept 3: Transactions

`transaction()` returns an async context manager for multi-statement atomic operations. On success, changes are committed. On exception, changes are rolled back. Use transactions whenever multiple writes must succeed or fail together.

- **What**: An async context manager that wraps multiple SQL statements in an atomic unit
- **Why**: Without transactions, a failure between two writes leaves the database in an inconsistent state
- **How**: `async with conn.transaction() as tx:` -- use `tx.execute()` inside; commit on exit, rollback on exception
- **When**: Use for any operation requiring multiple writes: transfers, multi-table updates, cascading inserts

An `UPDATE` that matches no row is **not** an error. If you credit an account that does not exist, the transaction still commits, and the money is gone. After each `UPDATE`, check that it changed exactly one row, and raise an exception if it did not. The exception makes the transaction roll back.

Store money in whole cents, as an integer, because decimal numbers are not exact. Only move money between accounts in the same currency, and only if the sender has enough.

### Concept 4: Infrastructure Stores

ConnectionManager is the foundation for all database-backed infrastructure in Kailash. The infrastructure module provides specialized stores (event sourcing, checkpointing, dead-letter queues, execution history, idempotency) that each take a ConnectionManager and create their own tables.

- **What**: Higher-level stores built on ConnectionManager for workflow infrastructure
- **Why**: Separates concerns -- ConnectionManager handles connections, stores handle domain logic
- **How**: `DBEventStoreBackend(conn)` takes an initialized ConnectionManager and calls its own `initialize()` to create tables
- **When**: Used internally by engines (ModelRegistry, DriftMonitor, etc.) and available for custom infrastructure

## Key API

| Method / Class        | Parameters                               | Returns             | Description                                |
| --------------------- | ---------------------------------------- | ------------------- | ------------------------------------------ |
| `ConnectionManager()` | `url: str`                               | `ConnectionManager` | Create with a database URL                 |
| `initialize()`        | --                                       | `None`              | Open the connection pool                   |
| `close()`             | --                                       | `None`              | Release all resources (safe to call twice) |
| `execute()`           | `query: str`, `*params`                  | cursor or `str`     | Run DDL/DML. SQLite: a cursor with `rowcount`. PostgreSQL: text such as `"UPDATE 1"` |
| `fetch()`             | `query: str`, `*params`                  | `list[dict]`        | Query rows, returned as list of dicts      |
| `fetchone()`          | `query: str`, `*params`                  | `dict or None`      | Query single row or None                   |
| `transaction()`       | --                                       | Context manager     | Atomic multi-statement transaction         |
| `create_index()`      | `name: str`, `table: str`, `column: str` | `None`              | Idempotent CREATE INDEX IF NOT EXISTS      |
| `detect_dialect()`    | `url: str`                               | `Dialect`           | Auto-detect database type from URL         |

## Code Walkthrough

```python
from __future__ import annotations

import asyncio

from kailash.db import ConnectionManager, DatabaseType, detect_dialect

# ── 1. Dialect detection ───────────────────────────────────────────
# ConnectionManager auto-detects the database type from the URL.
# Supported dialects: SQLite, PostgreSQL, MySQL.

sqlite_dialect = detect_dialect("sqlite:///local.db")
assert sqlite_dialect.database_type == DatabaseType.SQLITE

pg_dialect = detect_dialect("postgresql://user:pass@localhost/mydb")
assert pg_dialect.database_type == DatabaseType.POSTGRESQL

mysql_dialect = detect_dialect("mysql://user:pass@localhost/mydb")
assert mysql_dialect.database_type == DatabaseType.MYSQL

print(f"SQLite: {sqlite_dialect.database_type.value}")
print(f"PostgreSQL: {pg_dialect.database_type.value}")
print(f"MySQL: {mysql_dialect.database_type.value}")


# ── 2. ConnectionManager lifecycle ─────────────────────────────────
# Create with a URL, initialize to open the connection pool, then
# close when done. Always use async — ConnectionManager is async-only.


async def test_lifecycle():
    """Demonstrate the basic lifecycle: create, initialize, close."""
    conn = ConnectionManager("sqlite:///:memory:")

    # Before initialize(), the pool is None
    assert conn._pool is None, "Pool starts as None"
    assert conn.url == "sqlite:///:memory:"
    assert conn.dialect.database_type == DatabaseType.SQLITE

    # Initialize creates the connection pool
    await conn.initialize()
    assert conn._pool is not None, "Pool is created after initialize()"

    # Close releases all resources
    await conn.close()
    assert conn._pool is None, "Pool is None after close()"


asyncio.run(test_lifecycle())
print("Lifecycle: create -> initialize -> close")


# ── 3. Execute queries ─────────────────────────────────────────────
# execute() runs DDL/DML statements with dialect placeholder translation.
# Use canonical ? placeholders — ConnectionManager translates them to
# the target dialect automatically ($1 for PostgreSQL, %s for MySQL).


async def test_execute():
    """Create a table, insert rows, query them."""
    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()

    # DDL: create a table
    await conn.execute(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, score REAL)"
    )

    # DML: insert rows using ? placeholders
    await conn.execute(
        "INSERT INTO users (id, name, score) VALUES (?, ?, ?)", 1, "Alice", 95.5
    )
    await conn.execute(
        "INSERT INTO users (id, name, score) VALUES (?, ?, ?)", 2, "Bob", 87.0
    )
    await conn.execute(
        "INSERT INTO users (id, name, score) VALUES (?, ?, ?)", 3, "Carol", 92.3
    )

    # fetch() returns a list of dicts
    rows = await conn.fetch("SELECT * FROM users ORDER BY id")
    assert len(rows) == 3, "Three rows inserted"
    assert rows[0]["name"] == "Alice"
    assert rows[1]["name"] == "Bob"
    assert rows[2]["name"] == "Carol"
    print(f"Fetched {len(rows)} users: {[r['name'] for r in rows]}")

    # fetch() with parameters
    high_scorers = await conn.fetch("SELECT * FROM users WHERE score > ?", 90.0)
    assert len(high_scorers) == 2, "Alice and Carol score above 90"
    print(f"High scorers: {[r['name'] for r in high_scorers]}")

    # fetchone() returns a single dict or None
    alice = await conn.fetchone("SELECT * FROM users WHERE name = ?", "Alice")
    assert alice is not None
    assert alice["score"] == 95.5
    print(f"Alice: {alice}")

    nobody = await conn.fetchone("SELECT * FROM users WHERE name = ?", "Nobody")
    assert nobody is None, "fetchone() returns None when no match"
    print("fetchone() with no match returns None")

    await conn.close()


asyncio.run(test_execute())


# ── 4. Transactions ────────────────────────────────────────────────
# transaction() provides an async context manager for multi-statement
# atomic operations. On success, changes are committed. On exception,
# changes are rolled back.


async def test_transactions():
    """Demonstrate commit and rollback behavior."""
    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()

    # Store money in whole cents, as an integer. A float cannot store most
    # amounts of money exactly.
    # Here every account is in Singapore dollars. If yours are not, check that
    # both accounts use the same currency before you move money.
    await conn.execute(
        "CREATE TABLE accounts (id INTEGER PRIMARY KEY, sgd_cents INTEGER)"
    )
    await conn.execute("INSERT INTO accounts (id, sgd_cents) VALUES (?, ?)", 1, 10_000)
    await conn.execute("INSERT INTO accounts (id, sgd_cents) VALUES (?, ?)", 2, 5_000)

    # Successful transaction: transfer 25 dollars from account 1 to account 2.
    # The first UPDATE matches only if account 1 has enough money. The second
    # matches only if the new balance fits: SQLite can turn a whole number above
    # 9223372036854775807 into a float, which loses cents.
    async with conn.transaction() as tx:
        debit = await tx.execute(
            "UPDATE accounts SET sgd_cents = sgd_cents - ? "
            "WHERE id = ? AND sgd_cents >= ?",
            2_500,
            1,
            2_500,
        )
        credit = await tx.execute(
            "UPDATE accounts SET sgd_cents = sgd_cents + ? "
            "WHERE id = ? AND sgd_cents <= 9223372036854775807 - ?",
            2_500,
            2,
            2_500,
        )
        # An UPDATE that matches no row is not an error. Check that each one
        # changed exactly one row, or money could vanish when an id is wrong.
        # (On SQLite, execute() returns a cursor with a rowcount. PostgreSQL
        # returns text such as "UPDATE 1" instead, so compare with that there.)
        if debit.rowcount != 1 or credit.rowcount != 1:
            raise ValueError("Transfer failed: wrong account or too little money")

    rows = await conn.fetch("SELECT * FROM accounts ORDER BY id")
    assert rows[0]["sgd_cents"] == 7_500, "Account 1 debited"
    assert rows[1]["sgd_cents"] == 7_500, "Account 2 credited"
    print(f"After transfer: {rows}")

    # Failed transaction: rollback on error
    try:
        async with conn.transaction() as tx:
            await tx.execute(
                "UPDATE accounts SET sgd_cents = sgd_cents - ? WHERE id = ?", 99_900, 1
            )
            raise ValueError("Simulated business logic error")
    except ValueError:
        pass  # Expected — transaction rolled back

    rows_after = await conn.fetch("SELECT * FROM accounts ORDER BY id")
    assert rows_after[0]["sgd_cents"] == 7_500, "Rollback preserved original balance"
    print(f"After rollback: {rows_after}")

    # Wrong recipient: account 99 does not exist. The debit works, but the
    # credit changes no row. The check raises, so the debit is undone.
    try:
        async with conn.transaction() as tx:
            debit = await tx.execute(
                "UPDATE accounts SET sgd_cents = sgd_cents - ? "
                "WHERE id = ? AND sgd_cents >= ?",
                2_500,
                1,
                2_500,
            )
            credit = await tx.execute(
                "UPDATE accounts SET sgd_cents = sgd_cents + ? "
                "WHERE id = ? AND sgd_cents <= 9223372036854775807 - ?",
                2_500,
                99,
                2_500,
            )
            assert credit.rowcount == 0, "No row changed, and no error either"
            if debit.rowcount != 1 or credit.rowcount != 1:
                raise ValueError("Transfer failed: wrong account or too little money")
        assert False, "The transfer should have been refused"
    except ValueError:
        pass  # Expected — no money was lost

    account1 = await conn.fetchone("SELECT sgd_cents FROM accounts WHERE id = ?", 1)
    assert account1["sgd_cents"] == 7_500, "Account 1 kept its money"

    # Always use tx, not conn, inside the block. On SQLite, conn.execute()
    # saves the open transaction at once. A later error cannot undo it.
    try:
        async with conn.transaction() as tx:
            await tx.execute("UPDATE accounts SET sgd_cents = 0 WHERE id = ?", 2)
            await conn.execute("UPDATE accounts SET sgd_cents = 1 WHERE id = ?", 1)
            raise ValueError("Too late: the changes are already saved")
    except ValueError:
        pass

    rows_wrong = await conn.fetch("SELECT sgd_cents FROM accounts ORDER BY id")
    assert [r["sgd_cents"] for r in rows_wrong] == [1, 0], "Nothing was undone"
    print("Using conn inside a transaction broke the rollback")

    await conn.close()


asyncio.run(test_transactions())


# ── 5. Uninitialized access raises RuntimeError ────────────────────
# Calling execute/fetch/fetchone before initialize() raises RuntimeError
# with a clear message.


async def test_uninitialized():
    """Verify that uninitialized access is caught."""
    conn = ConnectionManager("sqlite:///:memory:")

    try:
        await conn.execute("SELECT 1")
        assert False, "Should have raised RuntimeError"
    except RuntimeError as e:
        assert "not initialized" in str(e).lower()
        print(f"Uninitialized access caught: {e}")

    try:
        await conn.fetch("SELECT 1")
        assert False, "Should have raised RuntimeError"
    except RuntimeError as e:
        print("fetch() also caught")

    try:
        await conn.fetchone("SELECT 1")
        assert False, "Should have raised RuntimeError"
    except RuntimeError as e:
        print("fetchone() also caught")


asyncio.run(test_uninitialized())


# ── 6. Index creation helper ───────────────────────────────────────
# create_index() wraps CREATE INDEX IF NOT EXISTS portably.


async def test_create_index():
    """Create an index on an existing table."""
    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()

    await conn.execute(
        "CREATE TABLE items (id INTEGER PRIMARY KEY, category TEXT, price REAL)"
    )
    await conn.execute(
        "INSERT INTO items (id, category, price) VALUES (?, ?, ?)", 1, "A", 10.0
    )

    # Create an index — idempotent, safe to call multiple times
    await conn.create_index("idx_items_category", "items", "category")
    await conn.create_index(
        "idx_items_category", "items", "category"
    )  # No error on duplicate

    # Verify the index works by querying
    rows = await conn.fetch("SELECT * FROM items WHERE category = ?", "A")
    assert len(rows) == 1
    print("Index created and query works")

    await conn.close()


asyncio.run(test_create_index())


# ── 7. Infrastructure stores — the bigger picture ──────────────────
# ConnectionManager is the foundation for all database-backed
# infrastructure in Kailash. The infrastructure module provides:
#
#   DBEventStoreBackend   — Workflow event sourcing
#   DBCheckpointStore     — Node-level checkpointing for recovery
#   DBDeadLetterQueue     — Failed message storage
#   DBExecutionStore      — Workflow execution history
#   DBIdempotencyStore    — Exactly-once execution guarantees
#   StoreFactory          — Auto-detects URL and creates all stores
#
# Each store takes a ConnectionManager and calls initialize() to
# create its own tables.

from kailash.infrastructure import StoreFactory


async def test_store_factory():
    """Show how StoreFactory wraps ConnectionManager."""
    # StoreFactory auto-detects the database from environment or URL.
    # Here we use the explicit URL constructor for demonstration.
    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()

    # The infrastructure stores all accept a ConnectionManager
    from kailash.infrastructure import DBEventStoreBackend, DBExecutionStore

    event_store = DBEventStoreBackend(conn)
    await event_store.initialize()

    exec_store = DBExecutionStore(conn)
    await exec_store.initialize()

    print("Infrastructure stores initialized on shared ConnectionManager")

    await conn.close()


asyncio.run(test_store_factory())


# ── 8. Placeholder translation ─────────────────────────────────────
# The dialect layer translates canonical ? placeholders to the target
# dialect's format. This means you write queries once and they work
# across SQLite, PostgreSQL, and MySQL.

from kailash.db import SQLiteDialect, PostgresDialect, MySQLDialect

sqlite_d = SQLiteDialect()
pg_d = PostgresDialect()
mysql_d = MySQLDialect()

query = "SELECT * FROM users WHERE id = ? AND name = ?"

sqlite_translated = sqlite_d.translate_query(query)
pg_translated = pg_d.translate_query(query)
mysql_translated = mysql_d.translate_query(query)

# SQLite keeps ? as-is
assert "?" in sqlite_translated
print(f"SQLite:      {sqlite_translated}")

# PostgreSQL uses $1, $2, ...
assert "$1" in pg_translated and "$2" in pg_translated
print(f"PostgreSQL:  {pg_translated}")

# MySQL uses %s
assert "%s" in mysql_translated
print(f"MySQL:       {mysql_translated}")

# ── 9. Double close is safe ────────────────────────────────────────
# Calling close() on an already-closed ConnectionManager is a no-op.


async def test_double_close():
    """Verify that double-close does not raise."""
    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()
    await conn.close()
    await conn.close()  # Should not raise
    print("Double close is safe")


asyncio.run(test_double_close())

print("PASS: 00-core/10_connection_manager")
```

### Step-by-Step Explanation

1. **Dialect detection**: `detect_dialect()` parses the URL prefix to determine the database type. This happens automatically inside ConnectionManager, but you can call it directly for inspection.

2. **Lifecycle**: Create with a URL, `initialize()` to open the pool, `close()` to release. The pool is `None` before init and after close. This pattern prevents resource leaks.

3. **Execute and fetch**: `execute()` runs DDL/DML statements. `fetch()` returns rows as a list of dicts. `fetchone()` returns one dict or `None`. All methods translate `?` placeholders to the target dialect automatically.

4. **Transactions**: `async with conn.transaction() as tx:` provides atomic multi-statement execution. Use `tx.execute()` inside the block. On success, changes commit. On any exception, changes roll back -- the database returns to its prior state. The transfer checks `rowcount` after each `UPDATE`, so a wrong account number cannot make money disappear. The first `UPDATE` also requires enough money in the sender's account.

5. **Uninitialized guard**: Calling `execute()`, `fetch()`, or `fetchone()` before `initialize()` raises `RuntimeError` with a clear message. This prevents silent failures from forgotten initialization.

6. **Index creation**: `create_index()` wraps `CREATE INDEX IF NOT EXISTS`, making it idempotent. Safe to call multiple times without error.

7. **Infrastructure stores**: `DBEventStoreBackend`, `DBExecutionStore`, and other stores take an initialized ConnectionManager and create their own tables. This is how engines like ModelRegistry and DriftMonitor get their persistence.

8. **Placeholder translation**: SQLite keeps `?`, PostgreSQL converts to `$1`/`$2`, MySQL converts to `%s`. You never write dialect-specific SQL.

9. **Double close safety**: Calling `close()` on an already-closed ConnectionManager is a no-op, preventing errors in cleanup code.

## Common Mistakes

| Mistake                                       | Correct Pattern                             | Why                                                                                         |
| --------------------------------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Forgetting `await conn.initialize()`          | Always initialize before queries            | Operations on an uninitialized manager raise `RuntimeError`                                 |
| Using `$1` or `%s` placeholders directly      | Use canonical `?` placeholders              | Dialect translation handles the conversion; hardcoded placeholders break on other databases |
| Not using transactions for multi-write ops    | `async with conn.transaction() as tx:`      | Without transactions, a failure between writes leaves data inconsistent                     |
| Calling `conn.execute()` inside a transaction | Use `tx.execute()` (the transaction object) | On SQLite, `conn.execute()` saves the open transaction at once, so a later error cannot undo it. On other databases it runs outside the transaction |
| Not checking how many rows changed            | Raise an error unless `rowcount == 1`       | An `UPDATE` that matches no row succeeds silently                                           |

## Exercises

1. Create a ConnectionManager with an in-memory SQLite database. Create a `products` table, insert three rows, and use `fetch()` with a `WHERE` clause to query products above a price threshold.

2. Write a transaction that transfers a quantity from one inventory item to another. Raise an error if either `UPDATE` does not change exactly one row. Simulate a failure mid-transaction and verify the rollback preserves the original quantities.

3. Use `detect_dialect()` to inspect the placeholder translation for all three supported databases. Write a helper function that logs the translated query for debugging purposes.

## Key Takeaways

- ConnectionManager provides async database operations with automatic dialect translation
- The lifecycle is create, initialize, close -- always initialize before queries
- Use canonical `?` placeholders; dialect translation to `$1`/`%s` is automatic
- `fetch()` returns list of dicts; `fetchone()` returns one dict or None
- Transactions provide atomic multi-statement execution with automatic rollback on error
- Check the row count after every `UPDATE`: matching no row is not an error
- Infrastructure stores (event sourcing, checkpointing, etc.) are built on ConnectionManager
- Double-close is safe; uninitialized access raises a clear RuntimeError

## Next Chapter

This concludes the Core SDK section. Continue to [Section 01: DataFlow](../01-dataflow/01_dataflow_model.md) for zero-config database operations, or jump to [Section 03: Kaizen](../03-kaizen/01_signatures.md) for the AI agent framework.
