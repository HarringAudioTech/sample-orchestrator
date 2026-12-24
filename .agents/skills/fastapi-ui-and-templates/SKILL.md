---
name: fastapi-ui-and-templates
description: >-
  Frontend, Jinja2 template, Tailwind CSS/DaisyUI styling, FastAPI router, and
  Playwright E2E conventions for Sample Orchestrator. Use when editing
  src/app.py, src/api/routes.py, src/ui/, src/templates/, src/static/, or
  tailwind.config.js.
---

# FastAPI UI and Templates

## Owned Paths

- `src/app.py` (routers, middleware, static mount, error handlers)
- `src/api/routes.py` (mounted at `/api`)
- `src/ui/` (`routes.py`, `manifest_routes.py`, `data_routes.py`,
  `loop_audition.py`)
- `src/templates/` (`base.html`, `macros/ui.html`, `ui/*.html`)
- `src/static/` (`css/input.css`, compiled `css/output.css`,
  `loop-workbench.js`)
- `tailwind.config.js`

## Stack & Conventions

- The active web UI uses **Jinja2 templates**, **Tailwind CSS 3**, and
  **DaisyUI 4**. Bootstrap and React are **not** installed.
- Reuse `src/templates/macros/ui.html` and the shared components in
  `src/static/css/input.css`.
- The `studio` theme is defined in `tailwind.config.js`.
- **Rebuild CSS** after changing templates, styles, theme tokens, or classes in
  static JS (Tailwind scans all static JavaScript):
  ```bash
  npm run build:css
  ```
- **Hiding elements safely:** Keep layout display classes (`flex`, `grid`, etc.)
  inside wrappers carrying the native `hidden` attribute, since Tailwind
  display utilities can override native hiding.
- **FastAPI/Starlette request attributes:** Use `request.url.path` and
  `request.path_params` for navigation in templates; Flask's `request.path` and
  `request.endpoint` are **not** available.
- **Router wiring in `src/app.py`:** `api_router` (prefixed `/api`),
  `ui_router`, `manifest_router`, and `data_router`.

## Verification

Run UI integration and real-browser Playwright E2E tests:

```bash
.venv/bin/python -m pytest tests/ui tests/e2e -q -o log_cli=false
```

- E2E fixtures start an isolated server and SQLite database with hardware
  libraries stubbed; Chromium must already be installed for Playwright.
- Responsive browser checks cover **320, 390, 768, and 1280** pixel widths,
  keyboard skip navigation, form labels, contained table overflow, and
  project/configuration navigation.
- Format changed Python files with `.venv/bin/python -m black <files>` and lint
  with `ruff check <files>`.
