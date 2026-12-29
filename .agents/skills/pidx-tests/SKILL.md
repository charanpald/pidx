---
name: pidx-tests
description: Write and run pidx-photos tests with synthetic data, explicit AAA phases, and mandatory project checks. Use when adding or modifying tests.
---

# pidx-photos testing

Read `AGENTS.md` § Documentation, typing, and test structure before writing tests.

## Required checks

Run these in order after meaningful changes:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
.venv/bin/ruff check src tests packaging
.venv/bin/black --check src tests packaging
.venv/bin/mypy src/focal tests packaging
.venv/bin/python packaging/check_conventions.py
.venv/bin/python -m pip check
.venv/bin/actionlint
```

Never claim a check passed unless it was executed.
See `AGENTS.md` for the scoped mutmut and branch coverage workflow.

## Test structure

- Every test follows Arrange–Act–Assert with explicit `# Arrange`, `# Act`, and `# Assert` comments.
- Workflow tests may repeat clearly separated AAA cycles.
- Exception tests use `# Act / Assert` with `pytest.raises`.
- Put worker/widget teardown under `# Cleanup`.
- Capture state-changing call results before asserting; do not hide actions inside assertions.

## Synthetic data and offline rules

- Tests must not require pretrained models, real weights or network downloads.
- Use injected providers, locally generated ONNX constants, generated tiny OpenCLIP weights, and synthetic JPEG catalogs.
- For face tests, block sockets and use synthetic ONNX sessions.
- For semantic tests, use generated safetensors checkpoints and the exact-streaming fallback; FAISS is optional.

## Qt and UI tests

- Run UI tests with `QT_QPA_PLATFORM=offscreen`.
- Use synthetic fixtures for grid/People/Search/Settings layouts; offscreen inspection is acceptable for layout regressions.
- Keep inference out of widgets; inject services or test doubles.

## Type and convention coverage

- `packaging/check_conventions.py` verifies docstrings, annotations, and AAA phases across `src/`, `tests/`, and `packaging/`.
- Add or update tests for changed behavior; the convention checker itself has regression coverage in `tests/test_conventions.py`.
