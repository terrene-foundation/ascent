# Chapter 6: Knowledge Items & Share Policies

## Overview

Knowledge items are the _objects_ in access decisions -- documents, datasets, reports, and secrets that carry classification levels and compartments. Knowledge Share Policies (KSPs) are the mechanism for controlled cross-department sharing. This chapter teaches you how to create classified items and establish sharing agreements between organizational units.

## Prerequisites

- [Chapter 5: 5-Step Access Enforcement](05_access.md)

## Concepts

### What is a Knowledge Item?

A `KnowledgeItem` represents any piece of information that needs access control. It carries:

- A **classification level** (PUBLIC through TOP_SECRET)
- An **owning unit** (the department or team responsible for it)
- Optional **compartments** (need-to-know groups; for SECRET and TOP_SECRET items the role must hold them all)

### What is a Knowledge Share Policy?

A KSP is a directional sharing agreement: the source unit shares data _with_ the target unit, up to a maximum classification level. KSPs are checked at Step 4d of the access algorithm. Without a KSP or a bridge (Chapter 7), cross-department access is denied at Step 5.

A KSP can only open access. It cannot forbid it: if one KSP does not allow an item, another KSP or a bridge still can.

### When to Use KSPs vs Bridges

- **KSPs** share at the _unit_ level -- all roles in the target unit gain access
- **Bridges** (Chapter 7) share at the _role_ level -- only specific roles gain access
- Use KSPs for systematic cross-department collaboration
- Use bridges for specific person-to-person working relationships

## Key API

| Class / Function       | Purpose                                                                      |
| ---------------------- | ---------------------------------------------------------------------------- |
| `KnowledgeItem`        | Frozen dataclass: item_id, classification, owning_unit_address, compartments |
| `KnowledgeSharePolicy` | Directional sharing agreement between units                                  |
| `can_access(...)`      | Access check that evaluates KSPs at Step 4d                                  |

## Code Walkthrough

### Step 1: Create Knowledge Items

```python
from kailash.trust import ConfidentialityLevel
from kailash.trust.pact import KnowledgeItem

public_doc = KnowledgeItem(
    item_id="doc-company-handbook",
    classification=ConfidentialityLevel.PUBLIC,
    owning_unit_address="D1",
    description="Employee handbook - public information",
)

secret_investigation = KnowledgeItem(
    item_id="case-2026-001",
    classification=ConfidentialityLevel.SECRET,
    owning_unit_address="D1-R1-T1",
    compartments=frozenset({"aml-cases", "sanctions"}),
    description="Active AML investigation case file",
)
```

Knowledge items are frozen -- classification cannot be downgraded after creation.

### Step 2: Create a Knowledge Share Policy

```python
from kailash.trust.pact import KnowledgeSharePolicy

ksp = KnowledgeSharePolicy(
    id="ksp-eng-to-finance",
    source_unit_address="D1",      # Engineering shares
    target_unit_address="D2",      # Finance receives
    max_classification=ConfidentialityLevel.RESTRICTED,
    created_by_role_address="D1-R1",
    active=True,
)
```

The KSP is directional: Engineering shares _with_ Finance, not the other way around.

### Step 3: KSP with Compartments

A KSP can record which compartments it is meant to share:

```python
compartmented_ksp = KnowledgeSharePolicy(
    id="ksp-compliance-share",
    source_unit_address="D1-R1-T1",
    target_unit_address="D2",
    max_classification=ConfidentialityLevel.CONFIDENTIAL,
    compartments=frozenset({"compliance-reports"}),
    created_by_role_address="D1-R1",
    active=True,
)
```

> **Security warning:** in this version `compartments` on a KSP is only a record. The access check does not read it, so this KSP shares items from **every** compartment, up to its classification cap. Step 7 shows this, and what to do instead.

### Step 4: KSP with Expiry

```python
from datetime import UTC, datetime, timedelta

expiring_ksp = KnowledgeSharePolicy(
    id="ksp-temp",
    source_unit_address="D1",
    target_unit_address="D2",
    max_classification=ConfidentialityLevel.RESTRICTED,
    created_by_role_address="D1-R1",
    active=True,
    expires_at=datetime.now(UTC) + timedelta(days=30),
)
```

### Step 5: KSP in Action

```python
from kailash.trust import TrustPosture
from kailash.trust.pact import (
    RoleClearance, RoleDefinition, VettingStatus, can_access, compile_org,
)
from kailash.trust.pact.config import DepartmentConfig, OrgDefinition

# A small org: Engineering is D1, Finance is D2
compiled = compile_org(OrgDefinition(
    org_id="ksp-demo", name="KSP Demo",
    departments=[
        DepartmentConfig(department_id="eng", name="Engineering"),
        DepartmentConfig(department_id="fin", name="Finance"),
    ],
    roles=[
        RoleDefinition(role_id="cto", name="CTO", is_primary_for_unit="eng"),
        RoleDefinition(role_id="cfo", name="CFO", is_primary_for_unit="fin"),
        RoleDefinition(role_id="analyst", name="Financial Analyst",
                       reports_to_role_id="cfo"),
    ],
))

clearances = {
    "D2-R1-R1": RoleClearance(
        role_address="D2-R1-R1",  # Financial Analyst
        max_clearance=ConfidentialityLevel.CONFIDENTIAL,
        vetting_status=VettingStatus.ACTIVE,
    ),
}

eng_memo = KnowledgeItem(
    item_id="eng-status-update",
    classification=ConfidentialityLevel.RESTRICTED,
    owning_unit_address="D1",
)

# Without KSP: Finance analyst CANNOT access Engineering data
without_ksp = can_access(
    role_address="D2-R1-R1", knowledge_item=eng_memo,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[], bridges=[],
)
assert without_ksp.allowed is False
assert without_ksp.step_failed == 5  # No path at all

# With KSP: Finance analyst CAN access Engineering data
with_ksp = can_access(
    role_address="D2-R1-R1", knowledge_item=eng_memo,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances, ksps=[ksp], bridges=[],
)
assert with_ksp.allowed is True
assert with_ksp.audit_details.get("access_path") == "ksp"
```

### Step 6: KSP Classification Cap

A KSP with `max_classification=RESTRICTED` cannot share CONFIDENTIAL items, even if the requesting role has CONFIDENTIAL clearance. No other path exists, so Step 5 denies:

```python
confidential_doc = KnowledgeItem(
    item_id="eng-confidential",
    classification=ConfidentialityLevel.CONFIDENTIAL,
    owning_unit_address="D1",
)

capped = can_access(
    role_address="D2-R1-R1", knowledge_item=confidential_doc,
    posture=TrustPosture.AUTONOMOUS, compiled_org=compiled,
    clearances=clearances,
    ksps=[ksp],  # max_classification=RESTRICTED
    bridges=[],
)
assert capped.allowed is False
assert capped.step_failed == 5  # No access path (KSP cap exceeded)
```

The cap limits this KSP only. It does not forbid the item. If a bridge or a second KSP allows the request, the answer is ALLOW.

### Step 7: KSP Compartments Are Not Checked

The analyst has CONFIDENTIAL clearance but holds no compartments. Ask for a report that belongs to the compartment `aml-cases`:

```python
from kailash.trust.pact import AccessDecision


def ask(
    level: ConfidentialityLevel, ksp_compartments: set[str], **extra
) -> AccessDecision:
    """The analyst, posture AUTONOMOUS, asks for an AML report."""
    report = KnowledgeItem(
        item_id="aml-report",
        classification=level,
        owning_unit_address="D1",
        compartments=frozenset({"aml-cases"}),
    )
    policy = KnowledgeSharePolicy(
        id="ksp-compartments",
        source_unit_address="D1",
        target_unit_address="D2",
        max_classification=level,
        compartments=frozenset(ksp_compartments),
    )
    clearance = RoleClearance(
        role_address="D2-R1-R1",
        max_clearance=level,
        vetting_status=VettingStatus.ACTIVE,
        **extra,
    )
    return can_access(
        role_address="D2-R1-R1",
        knowledge_item=report,
        posture=TrustPosture.AUTONOMOUS,
        compiled_org=compiled,
        clearances={"D2-R1-R1": clearance},
        ksps=[policy],
        bridges=[],
    )


CONFIDENTIAL = ConfidentialityLevel.CONFIDENTIAL
SECRET = ConfidentialityLevel.SECRET

# The KSP lists other compartments only, or none at all.
# Danger: the item is shared in both cases.
assert ask(CONFIDENTIAL, {"compliance-reports"}).allowed is True
assert ask(CONFIDENTIAL, set()).allowed is True
```

Compartments do work when the item is SECRET or TOP_SECRET. Step 3 of the access algorithm then checks what the **role** holds, before any KSP is read:

```python
refused = ask(SECRET, {"aml-cases"})
assert refused.allowed is False
assert refused.step_failed == 3
assert ask(SECRET, set(), compartments=frozenset({"aml-cases"})).allowed is True
```

So classify an item as SECRET or TOP_SECRET if it must stay inside a compartment. The limits that a KSP really applies are its two units, `max_classification`, `active` and `expires_at`. If you leave out `expires_at`, the KSP never expires.

## Common Mistakes

1. **Bidirectional assumption** -- KSPs are directional. Engineering sharing with Finance does not mean Finance shares with Engineering. Create two KSPs for bidirectional access.

2. **Ignoring the classification cap** -- A KSP never shares items above its own `max_classification`, even if the role has a higher clearance.

3. **Relying on `compartments` of a KSP** -- It is a record, not a check. The KSP shares items from every compartment, up to its classification cap.

4. **Confusing owning_unit_address with role_address** -- The owning unit should be a D or T address (structural unit), not an R address (role).

## Exercises

1. **Cross-Department Sharing**: Create two departments. Establish a KSP that allows the second department to read RESTRICTED items from the first. Verify with `can_access()`.

2. **Classification Ceiling**: Create a CONFIDENTIAL item and a RESTRICTED-capped KSP. Verify that access is denied with `step_failed == 5`, even when the role has sufficient clearance. Then add a second KSP with a CONFIDENTIAL cap and check again.

3. **Expiring KSP**: Create a KSP that expires in 1 hour and another that expired 1 hour ago. Test how each affects `can_access()`.

## Key Takeaways

- Knowledge items carry classification, ownership, and optional compartments
- KSPs enable controlled cross-department sharing at Step 4d
- KSPs are directional: source shares with target
- KSPs have their own classification ceiling that cannot be exceeded
- A KSP opens access; it cannot forbid what another KSP or a bridge allows
- `compartments` on a KSP is not checked in this version, so classify such items as SECRET or TOP_SECRET
- All knowledge and KSP objects are frozen (immutable)

## Next Chapter

[Chapter 7: Cross-Functional Bridges](07_bridges.md) -- Role-level access paths for specific cross-boundary working relationships.
