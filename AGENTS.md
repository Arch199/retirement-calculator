# Agent Instructions

## Decisions Log (DECISIONS.md)

- `DECISIONS.md` records **ONLY** explicit decisions made by the user.
- Never write unilateral agent assumptions, guesses, or internal implementation details into `DECISIONS.md`.
- Whenever the user makes or updates a requirement or modeling choice, update `DECISIONS.md` immediately.
- Ask the user when encountering a genuine modeling ambiguity not already answered in `DECISIONS.md`.

## Project

This repository contains a Streamlit retirement calculator in `app.py`. The app models a configurable retirement plan with global assumptions, multiple people, multiple taxable brokerage accounts with tracked cost basis, progressive ordinary and capital gains taxes, mixed currencies, real/nominal output toggling, and toggleable Monte Carlo simulation.

## Code Structure

- Keep pure calculation logic in typed modules (`models.py`, `taxes.py`, `persistence.py`, `calculator.py`, `monte_carlo.py`) and keep `app.py` focused on Streamlit UI, input widgets, and display code.
- Use explicit imports like `import constants` and `import calculator` instead of wildcard/glob imports (`import *`) so Streamlit hot reloading and static analysis behave cleanly.
- `models.py` owns the strongly typed domain dataclasses, enums, currency conversion helpers, and `validate_plan`.
- `taxes.py` owns the code-defined `TAX_REGIMES`, ordinary income tax, stacked capital gains tax, and withdrawal gross-up solver.
- `persistence.py` owns v2 JSON serialization/deserialization and one-way migration from legacy v1 JSON plans.
- `calculator.py` owns the deterministic yearly/monthly projection engine, holdings rollups, and deterministic retirement solvers.
- `monte_carlo.py` owns the vectorized Monte Carlo simulation and target-success-rate solvers.
- Monetary values are converted to USD for calculations and converted to `display_currency` (and optionally deflated to real dollars) for output.

## Configuration Rules

- Monetary inputs must carry a currency code.
- Income and pre-/post-retirement expenses are set per person; account balances, cost basis, contribution shares, return rates, and volatilities are set per account.
- Portfolio totals are derived from account balances; do not add a duplicate global portfolio input.
- Inflation, start year, retirement year, and end year remain global assumptions.
- Tax regimes are selected per person from the code-defined `TAX_REGIMES` presets (`US federal 2026` Single and `Hong Kong salaries tax 2025/26`). Do not make bracket rows user-editable.
- Default currencies are USD, HKD, and AUD.
- Exchange rates in `currencies` mean: one unit of the currency equals this many USD.
- The display currency must be selected from currencies present in the plan.
- Preserve JSON download/upload compatibility (including one-way v1 migration) when changing the configuration shape.

## Testing

Tests live in `tests/` (`test_persistence.py`, `test_taxes.py`, `test_calculator.py`, `test_monte_carlo.py`, `test_app.py`) and use pytest. Add or update focused tests for every calculation, UI, or configuration behavior change.

MANDATORY TDD RULE: do not change calculator logic before a failing regression test exists. If a feature or bug fix is requested, add or update the pytest case first, run the relevant test to confirm it fails for the expected reason, then implement the minimal fix, then rerun the relevant pytest tests to confirm the behavior.

This is not optional. A patch without a corresponding regression test is considered incomplete.

DO NOT try to "run tests" by manually executing Python code. You should instead add tests to the test suite so they can permanently track regressions.

Run the suite with:

```bash
./.venv/bin/python -m pytest -q
```

(Or `./.venv/Scripts/python -m pytest -q` on Windows.)

Use pytest tests for smoke checks. Do not replace them with ad hoc `python -c` assertions, notebook cells, or other manual checks. If a behavior is being validated, it belongs in a test file, not in a one-off terminal command.

## Editing Guidelines

- Keep changes focused and preserve existing public helper names unless a change requires otherwise.
- Avoid unrelated formatting or refactoring.
- Do not commit changes or create branches unless explicitly requested.
- If dependencies change, update `requirements.txt`.
- Validate changed Python files for editor diagnostics and run the relevant pytest tests before finishing.
