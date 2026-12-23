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


# Money is stored in whole cents, as an int. A float cannot store most amounts
# exactly, so sums go wrong and a correct transfer may be refused.
assert 0.1 + 0.2 != 0.3, "Floats are not exact"


@db.model
class Account:
    id: str
    owner: str
    balance_cents: int
    currency: str = "SGD"


async def balance(account_id: str) -> int:
    """Read a balance, in cents, from the database."""
    return (await db.express.read("Account", account_id))["balance_cents"]


async def all_balances() -> dict[str, int]:
    """Read the balance of every account."""
    return {a["id"]: a["balance_cents"] for a in await db.express.list("Account")}


# DataFlow names the table for Account "accounts". Each "?" stands for a
# value. Never paste values into the SQL text yourself.

# Both statements also name the currency. 5 US dollars are not 5 Singapore
# dollars, so an account in another currency must not match.

DEBIT = (
    "UPDATE accounts SET balance_cents = balance_cents - ? "
    "WHERE id = ? AND currency = ? AND balance_cents >= ?"
)
# 9223372036854775807 is the largest whole number SQLite can store. Above it,
# SQLite can switch to a float, which loses cents. So a credit that does not
# fit must match no row.
CREDIT = (
    "UPDATE accounts SET balance_cents = balance_cents + ? "
    "WHERE id = ? AND currency = ? AND balance_cents <= 9223372036854775807 - ?"
)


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
    conn: ConnectionManager,
    source: str,
    target: str,
    amount_cents: int,
    currency: str = "SGD",
) -> None:
    """Move money between two accounts in one currency, or change nothing."""
    # A negative amount would move money the wrong way
    if type(amount_cents) is not int or amount_cents <= 0:
        raise ValueError("Amount must be a whole number of cents above 0")

    async with conn.transaction() as tx:
        # No row matches if the account is unknown, has too little money, or
        # uses another currency
        await change_one(
            tx,
            "Cannot debit the sender",
            DEBIT,
            amount_cents,
            source,
            currency,
            amount_cents,
        )
        await change_one(
            tx,
            "Cannot credit the recipient",
            CREDIT,
            amount_cents,
            target,
            currency,
            amount_cents,
        )


async def assert_rejected(
    conn: ConnectionManager, source: str, target: str, amount_cents, reason: str
) -> None:
    """Check that a transfer fails for this reason and changes no balance."""
    before = await all_balances()
    message = "no error"
    try:
        await transfer(conn, source, target, amount_cents)
    except ValueError as e:
        message = str(e)
    assert await all_balances() == before, "A balance changed"
    assert message == reason


async def main():
    await db.initialize()

    # Seed data
    for account_id, owner, cents, currency in [
        ("alice", "Alice", 100_000, "SGD"),  # 1,000.00 Singapore dollars
        ("bob", "Bob", 50_000, "SGD"),
        ("dana", "Dana", 0, "USD"),
    ]:
        await db.express.create(
            "Account",
            {
                "id": account_id,
                "owner": owner,
                "balance_cents": cents,
                "currency": currency,
            },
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
        await change_one(tx, "Debit failed", DEBIT, 20_000, "alice", "SGD", 20_000)
        await change_one(tx, "Credit failed", CREDIT, 20_000, "bob", "SGD", 20_000)

    # The block ended normally, so both changes were saved
    assert await balance("alice") == 80_000
    assert await balance("bob") == 70_000
    print("Committed: alice=80000 cents, bob=70000 cents")

    # ── 3. ROLLBACK — an exception undoes everything ────────────────
    # If an exception leaves the block, the database undoes every change
    # made in it. The exception then continues, so you can handle it.

    # Alice is debited first, but "carol" has no account. The credit changes
    # no row, so transfer() raises, and Alice gets her money back.
    await assert_rejected(conn, "alice", "carol", 2_500, "Cannot credit the recipient")

    # Dana's account is in US dollars, so the credit matches no row either
    await assert_rejected(conn, "alice", "dana", 2_500, "Cannot credit the recipient")

    # Alice does not have this much money
    await assert_rejected(conn, "alice", "bob", 999_900, "Cannot debit the sender")

    # A credit that does not fit is refused, and no cents are lost
    huge = 9_223_372_036_854_775_807
    try:
        async with conn.transaction() as tx:
            await change_one(tx, "Too large", CREDIT, huge, "bob", "SGD", huge)
    except ValueError as e:
        assert str(e) == "Too large"
    else:
        raise AssertionError("A balance that is too large was accepted")
    assert await balance("bob") == 70_000

    # These are refused before a transaction starts
    for bad_amount in (0, -5_000, 25.5):
        await assert_rejected(
            conn,
            "alice",
            "bob",
            bad_amount,
            "Amount must be a whole number of cents above 0",
        )

    # A correct transfer can use the last cent
    await transfer(conn, "bob", "alice", 70_000)
    assert await balance("bob") == 0
    await transfer(conn, "alice", "bob", 70_000)

    assert await balance("alice") == 80_000
    assert await balance("bob") == 70_000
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
        await change_one(tx, "Credit failed", CREDIT, 5_000, "alice", "SGD", 5_000)

        await tx.execute("SAVEPOINT before_bonus")
        # A mistake: far too much money
        await change_one(
            tx, "Credit failed", CREDIT, 100_000_000, "bob", "SGD", 100_000_000
        )
        await tx.execute("ROLLBACK TO SAVEPOINT before_bonus")

        await change_one(tx, "Credit failed", CREDIT, 2_500, "bob", "SGD", 2_500)

    assert await balance("alice") == 85_000, "Change before the savepoint is kept"
    assert await balance("bob") == 72_500, "Only the correct bonus is saved"
    print("Savepoint: the mistake was undone, the rest was committed")

    # ── 6. Edge case: a transaction inside a transaction ────────────
    # Do not open a second transaction() inside the first. SQLite refuses
    # it. The error leaves the outer block too, so everything is undone.

    try:
        async with conn.transaction() as outer:
            await change_one(outer, "Credit failed", CREDIT, 100, "alice", "SGD", 100)
            async with conn.transaction():
                pass
        assert False, "Should have raised OperationalError"
    except Exception as e:
        assert type(e).__name__ == "OperationalError"
        assert "within a transaction" in str(e)

    assert await balance("alice") == 85_000, "The outer change was undone"
    print("Nested transaction refused: use a savepoint instead")

    # ── Cleanup ─────────────────────────────────────────────────────
    await conn.close()
    await db.close_async()


asyncio.run(main())

tmp_dir.cleanup()

print("PASS: 01-dataflow/07_transactions")
