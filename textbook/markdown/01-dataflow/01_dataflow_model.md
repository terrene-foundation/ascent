# Chapter 1: DataFlow Model Definition

## Overview

Every DataFlow application starts with **models** -- Python classes decorated with `@db.model` that define your database schema. The decorator registers the class, maps Python type annotations to database column types, and auto-generates CRUD nodes. This chapter teaches you how to define models, inspect their fields, and initialize the database.

## Prerequisites

- Python 3.11+ installed
- Kailash DataFlow installed (`pip install kailash-dataflow`)
- Completed the Core SDK chapters (workflow basics)

## Concepts

### Concept 1: The @db.model Decorator

The `@db.model` decorator transforms a plain Python class into a DataFlow model. It registers the class with the DataFlow instance, creates corresponding CRUD workflow nodes, and maps type annotations to database column types.

- **What**: A decorator that converts a Python class into a database-backed model with auto-generated CRUD operations
- **Why**: Eliminates boilerplate for table creation, column mapping, and CRUD node generation -- you declare your schema once and DataFlow handles the rest
- **How**: The decorator reads the class's type annotations and default values, registers the model internally, and generates typed nodes (e.g., `ProductCreateNode`, `ProductReadNode`, `ProductListNode`)
- **When**: Use `@db.model` for every entity you want to persist. This is the standard entry point for all DataFlow data operations

### Concept 2: Field Types and Defaults

Model fields use standard Python type annotations: `str`, `int`, `float`, `bool`, and `datetime`. Fields without a default value are **required** -- they must be provided when creating a record. Fields with a default value are **optional** -- the default is applied automatically if the field is omitted.

- **What**: Python type annotations that map to database column types, with optional default values
- **Why**: DataFlow needs the types to create the right columns and to save records
- **How**: `str` maps to TEXT, `int` to INTEGER, `float` to REAL, `bool` to BOOLEAN. Defaults are stored in model metadata and applied during record creation
- **When**: Always declare types for every field, and never write them in quotes. Use defaults for fields that have a sensible fallback (e.g., `active: bool = True`)

### Concept 3: Model Registration and Inspection

After decorating a class, you can inspect registered models and their fields using `db.get_models()` and `db.get_model_fields("ModelName")`. This is useful for debugging, documentation generation, and runtime schema introspection.

### Concept 4: Initialization

`db.initialize()` is an async method that creates the database tables for your models. Call it once, before your first operation.

On SQLite, this version of `initialize()` logs `Database connection validation failed` and returns `False`, even when the database works. Do not rely on the return value there. Save a record and read it back, as the example does.

```mermaid
flowchart LR
    A["@db.model class Product"] --> B[Decorator scans annotations]
    B --> C[Register model metadata]
    C --> D[Auto-generate CRUD nodes]
    D --> E[ProductCreateNode]
    D --> F[ProductReadNode]
    D --> G[ProductUpdateNode]
    D --> H[ProductListNode]
    C --> I[db.initialize: create table]
```

### Key API

| Method / Decorator      | Parameters          | Returns         | Description                              |
| ----------------------- | ------------------- | --------------- | ---------------------------------------- |
| `DataFlow()`            | `database_url: str` | `DataFlow`      | Create a DataFlow instance               |
| `@db.model`             | (class)             | decorated class | Register a class as a database model     |
| `db.get_models()`       | --                  | `dict`          | All registered model names and metadata  |
| `db.get_model_fields()` | `model_name: str`   | `dict`          | Field definitions for a model            |
| `db.initialize()`       | --                  | `bool` (async)  | Create tables. Returns `False` on SQLite in this version, even when all is well |
| `db.close_async()`      | --                  | `None` (async)  | Close connections and clean up           |

## Code Walkthrough

```python
# Do not add "from __future__ import annotations" to a file with DataFlow
# models. It turns every field type into text, and then this version of
# DataFlow cannot save records (see section 7).

import asyncio
import os
import tempfile

from dataflow import DataFlow

# -- 1. Create a DataFlow instance -------------------------------------------
# DataFlow connects to a database. SQLite is simplest for tutorials.
# In production, use PostgreSQL via DATABASE_URL environment variable.
# cache_enabled=False always reads the real data. The next tutorial,
# 02_express_crud.py, shows why this matters.

tmp_dir = tempfile.TemporaryDirectory()
db_path = os.path.join(tmp_dir.name, "textbook_dataflow_01.db")
db = DataFlow(database_url=f"sqlite:///{db_path}", cache_enabled=False)

# -- 2. Define a model with @db.model ----------------------------------------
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
assert fields["name"]["required"] is True, "name has no default -- required"
assert fields["in_stock"]["required"] is False, "in_stock has default -- optional"
assert fields["in_stock"]["default"] is True

print(f"Registered models: {list(registered_models.keys())}")
print(f"Product fields: {list(fields.keys())}")

# -- 3. Multiple models ------------------------------------------------------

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

# -- 4. Initialize the database ----------------------------------------------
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

    # -- 5. Table name mapping -----------------------------------------------
    # By default, class names are converted to snake_case table names:
    #   Product -> products
    #   Customer -> customers
    #   Order -> orders
    # Override with __tablename__ class attribute if needed.

    # Cleanup
    await db.close_async()

asyncio.run(main())

# -- 6. Edge case: custom table name -----------------------------------------

db2 = DataFlow(database_url=f"sqlite:///{db_path}", cache_enabled=False)

@db2.model
class AuditLog:
    __tablename__ = "custom_audit_logs"
    action: str
    details: str

# The table name override is respected
model_info = db2._models.get("AuditLog", {})
assert model_info.get("table_name") == "custom_audit_logs"

# -- 7. Edge case: field types written as text -------------------------------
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
```

### Step-by-Step Explanation

1. **Import**: `DataFlow` is the primary import from the `dataflow` package. It is the central object that manages models, connections, and CRUD operations.

2. **DataFlow instance**: `DataFlow(database_url=...)` creates a connection manager. For tutorials, SQLite is the simplest backend. In production, use PostgreSQL via the `DATABASE_URL` environment variable.

3. **Defining a model**: The `@db.model` decorator reads the class's type annotations (`name: str`, `price: float`, etc.) and registers the class as a database model. Fields without defaults (`name`, `price`, `category`) are required. Fields with defaults (`in_stock: bool = True`) are optional.

4. **Inspecting models**: `db.get_models()` returns a dictionary of all registered model names. `db.get_model_fields("Product")` returns field metadata including type, required status, and default values. This is useful for debugging and runtime introspection.

5. **Multiple models**: You can register as many models as you need on the same DataFlow instance. Each one gets its own table and CRUD nodes.

6. **Initialization**: `await db.initialize()` creates the database tables for all registered models. This is an async operation. In a script, put `await` inside an `async def` function and start it with `asyncio.run()`. In a Jupyter cell, you can use `await` directly. The example then saves a customer and lists it, to check that the database works.

7. **Table name mapping**: By default, `Product` becomes the `products` table (snake_case, pluralized). Override this with `__tablename__ = "custom_name"` on the class.

8. **Field types written as text**: `id: "str"` is text, not a type. `create()` then returns `"success": False` and saves nothing. The line `from __future__ import annotations` has the same effect on every field, so leave it out of files with DataFlow models.

9. **Cleanup**: Always call `await db.close_async()` to close the database connections. Without it, the program does not end.

## Common Mistakes

| Mistake                                   | Correct Pattern                               | Why                                                                                                |
| ----------------------------------------- | --------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Adding `from __future__ import annotations` | Leave it out of files with DataFlow models    | It turns field types into text. Then `create()` fails without raising an error                     |
| Forgetting `await` on `db.initialize()`   | `await db.initialize()`                       | `initialize()` is async. Without `await`, you get a coroutine object instead of executing it.      |
| Using `pandas` types as field annotations | Use `str`, `int`, `float`, `bool`, `datetime` | DataFlow uses standard Python types, not pandas dtypes. `pd.Int64Dtype` is not a valid annotation. |
| Hardcoding database paths in production   | `database_url=os.environ["DATABASE_URL"]`     | Hardcoded paths break across environments. Use environment variables for all connection strings.   |

## Exercises

1. Define a `BlogPost` model with fields `title: str`, `content: str`, `author: str`, `published: bool = False`, and `views: int = 0`. Register it, initialize the database, and verify that `published` and `views` are optional with their correct defaults.
2. Create two DataFlow instances pointing at different SQLite files. Register a `User` model on each. Verify that models registered on one instance are not visible on the other.
3. Use `__tablename__` to map a class named `HTTPRequestLog` to a table named `http_logs`. Verify the mapping is correct by inspecting the internal model info.

## Key Takeaways

- `DataFlow(database_url=...)` is the entry point for all database operations
- `@db.model` registers a class as a database model with auto-generated CRUD
- Python type annotations (`str`, `int`, `float`, `bool`) map directly to database column types
- Fields without defaults are required; fields with defaults are optional
- `db.initialize()` (async) creates the tables; on SQLite, test the database with a real query, not with its return value
- Never write field types in quotes, and do not use `from __future__ import annotations` with DataFlow models
- `db.get_models()` and `db.get_model_fields()` provide runtime schema introspection
- Override table names with `__tablename__` when the default snake_case convention does not fit

## Next Chapter

[Chapter 2: Express CRUD](02_express_crud.md) -- Perform Create, Read, Update, and Delete operations using the Express API for fast single-record operations.
