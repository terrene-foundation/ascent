# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — DataFlow / Transaction Management
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Change several records as one unit, with commit, rollback
#            and savepoints
# LEVEL: Advanced
# PARITY: Full — Rust has DataFlowTransaction with RAII rollback
# VALIDATES: ConnectionManager.transaction() on a DataFlow database,
#            commit/rollback semantics, row counts, SAVEPOINT,
#            the limits of db.transactions
#
# Run: uv run python textbook/python/01-dataflow/07_transactions.py
# ════════════════════════════════════════════════════════════════════════
"""

# (Do not add "from __future__ import annotations" here: DataFlow needs the
# real field types. See 01_dataflow_model.py.)

import asyncio
import os
import tempfile

from dataflow import DataFlow
from dataflow.features.transactions import TransactionManager
from kailash.db import ConnectionManager

# ── Setup ───────────────────────────────────────────────────────────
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

    # ── 1. CHOOSE the right tool ────────────────────────────────────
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

    # ── 2. COMMIT — all changes are saved together ──────────────────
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

    # ── 3. ROLLBACK — an exception undoes everything ────────────────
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

    # ── 4. ISOLATION — other transactions at the same time ──────────
    # The isolation level sets how much a transaction is affected by others
    # that run at the same time. transaction() has no setting for it:
    #   - SQLite allows one writer at a time, which is the strictest level
    #   - PostgreSQL uses its default, "READ COMMITTED"
    # Our DEBIT checks the balance and changes it in one UPDATE. So two
    # transfers at the same time cannot both spend the same money.

    # ── 5. SAVEPOINT — undo part of a transaction ───────────────────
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

    # ── 6. Edge case: a transaction inside a transaction ────────────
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

    # ── Cleanup ─────────────────────────────────────────────────────
    await conn.close()
    await db.close_async()


asyncio.run(main())

tmp_dir.cleanup()

print("PASS: 01-dataflow/07_transactions")
