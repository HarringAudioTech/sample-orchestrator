---
name: data-model-and-sessions
description: >-
  SQLModel schema, relationship typing, JSON column helpers, and database
  session lifecycle rules for Sample Orchestrator. Use when editing
  src/database/models.py, src/database/utils.py, src/core/project.py, or
  src/core/project_manager.py.
---

# Data Model and Sessions

## Owned Paths

- `src/database/models.py`
- `src/database/utils.py`
- `src/core/project.py`
- `src/core/project_manager.py`

## Critical SQLModel Typing Rule

`src/database/models.py` **must** use `typing.List` and `typing.Optional` on
SQLModel relationship fields — **not** PEP 585 (`list[...]`) or PEP 604
(`X | None`). Modern shorthand silently breaks SQLModel relationship
resolution. `pyproject.toml` configures a Ruff `per-file-ignores` rule for
`src/database/models.py` (`UP006`, `UP007`, `UP035`, `UP045`, `UP037`) to
preserve this requirement.

## Session Lifecycle

- **FastAPI routes:** Inject a session with `Depends(get_db)` from
  `src/database/utils.py`. It commits on success, rolls back on exception, and
  always closes the session.
- **Non-request code (CLI, background tasks, helpers):** Use
  `with session_scope() as session:` from `src/database/utils.py`.
- **Never** manually call `next(get_db())` or hold unclosed generators.
- When modifying session handling, verify with:
  ```bash
  .venv/bin/python -m tests.utils.db_session_checker
  ```

## Schema Patterns

- **JSON text columns:** Always parse via `_json_dict_field` or
  `_json_list_field` in `src/database/models.py` so corrupt or wrong-typed JSON
  degrades cleanly to `{}` or `[]`.
- **Single Table Inheritance (STI):** `ProjectModel` (`projects` table) stores
  all `ProjectType` variants (`sample_pack`, `virtual_instrument`,
  `construction_kit`), with compatibility aliases `VirtualInstrumentModel`,
  `ConstructionKitProjectModel`, and `SamplePackModel`.
- **Cascades:** Relationships on `ProjectModel`, `RecordingModel`,
  `SampleModel`, `MidiCaptureSessionModel`, and `ManifestModel` configure
  `cascade="all, delete-orphan"` — preserve these when adding child tables.

## Verification

Use the `engine`, `session`, and `client` fixtures from `tests/conftest.py`
(shared in-memory SQLite + `app.dependency_overrides[get_db]`).

```bash
.venv/bin/python -m pytest \
  tests/database \
  tests/api/test_api_database_session.py \
  tests/ui/test_database_session_handling.py \
  -q -o log_cli=false
```
