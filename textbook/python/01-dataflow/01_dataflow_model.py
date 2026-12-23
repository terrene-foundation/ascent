# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — DataFlow / Model Definition
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Define database models using @db.model decorator and field types
# LEVEL: Basic
# PARITY: Full — Rust uses ModelDefinition::new() with FieldType enum;
#         Python uses @db.model decorator with type annotations
# VALIDATES: DataFlow(), @db.model decorator, field type mapping, initialize()
#
# Run: uv run python textbook/python/01-dataflow/01_dataflow_model.py
# ════════════════════════════════════════════════════════════════════════
"""

# Do not add "from __future__ import annotations" to a file with DataFlow
# models. It turns every field type into text, and then this version of
# DataFlow cannot save records (see section 7).

import asyncio
import os
import tempfile

from dataflow import DataFlow

# ── 1. Create a DataFlow instance ───────────────────────────────────
# DataFlow connects to a database. SQLite is simplest for tutorials.
# In production, use PostgreSQL via DATABASE_URL environment variable.
# cache_enabled=False always reads the real data. The next tutorial,
# 02_express_crud.py, shows why this matters.

tmp_dir = tempfile.TemporaryDirectory()
db_path = os.path.join(tmp_dir.name, "textbook_dataflow_01.db")
db = DataFlow(database_url=f"sqlite:///{db_path}", cache_enabled=False)

# ── 2. Define a model with @db.model ───────────────────────────────
# The decorator registers the class, creates CRUD nodes, and maps
# Python type annotations to database column types.
#
# Supported types: str, int, float, bool, datetime
# Fields with defaults are optional; fields without are required.


@db.model
class Product:
    name: str
    price: float
    category: str
    in_stock: bool = True


# Verify the model was registered
registered_models = db.get_models()
assert "Product" in registered_models, "Product model should be registered"

# Inspect model fields
fields = db.get_model_fields("Product")
assert "name" in fields, "name field registered"
assert "price" in fields, "price field registered"
assert "category" in fields, "category field registered"
assert "in_stock" in fields, "in_stock field registered"

# Required vs optional: fields with defaults are not required
assert fields["name"]["required"] is True, "name has no default — required"
assert fields["in_stock"]["required"] is False, "in_stock has default — optional"
assert fields["in_stock"]["default"] is True

print(f"Registered models: {list(registered_models.keys())}")
print(f"Product fields: {list(fields.keys())}")

# ── 3. Multiple models ─────────────────────────────────────────────


@db.model
class Customer:
    email: str
    name: str
    tier: str = "free"


@db.model
class Order:
    customer_email: str
    product_name: str
    quantity: int
    total: float


all_models = db.get_models()
assert len(all_models) >= 3, "Three models registered"
assert "Customer" in all_models
assert "Order" in all_models

# ── 4. Initialize the database ─────────────────────────────────────
# initialize() is async. It creates a table for every model.
#
# On SQLite, this version of initialize() logs "Database connection
# validation failed" and returns False, even when the database works. So do
# not rely on the return value there. Save a record and read it back.


async def main():
    await db.initialize()

    # "id" is not declared in Customer, so the database assigns a number
    await db.express.create("Customer", {"email": "ann@example.com", "name": "Ann"})
    customers = await db.express.list("Customer")
    assert len(customers) == 1, "The database works"
    assert customers[0]["name"] == "Ann"
    assert customers[0]["tier"] == "free", "Default value applied"
    print(f"DataFlow is ready with {len(all_models)} models")

    # ── 5. Table name mapping ───────────────────────────────────────
    # By default, class names are converted to snake_case table names:
    #   Product → products
    #   Customer → customers
    #   Order → orders
    # Override with __tablename__ class attribute if needed.

    # Cleanup
    await db.close_async()


asyncio.run(main())

# ── 6. Edge case: custom table name ────────────────────────────────

db2 = DataFlow(database_url=f"sqlite:///{db_path}", cache_enabled=False)


@db2.model
class AuditLog:
    __tablename__ = "custom_audit_logs"
    action: str
    details: str


# The table name override is respected
model_info = db2._models.get("AuditLog", {})
assert model_info.get("table_name") == "custom_audit_logs"

# ── 7. Edge case: field types written as text ──────────────────────
# "str" in quotes is text, not a type. "from __future__ import annotations"
# does the same to every field, without showing it. create() then fails. It
# does not raise an error: it returns a dictionary with "success": False.


@db2.model
class TextTypes:
    id: "str"
    name: "str"


async def try_text_types():
    result = await db2.express.create("TextTypes", {"id": "t1", "name": "Ann"})
    await db2.close_async()
    return result


failed = asyncio.run(try_text_types())
assert failed["success"] is False, "Nothing was saved"
print("Field types written as text: create() failed")

# Cleanup: remove the temporary folder
tmp_dir.cleanup()

print("PASS: 01-dataflow/01_dataflow_model")
