# Agent Instructions

## Project

This repository contains a single-file Streamlit retirement calculator in `app.py`. The app models a configurable retirement plan with global assumptions, multiple people, multiple accounts per person, progressive tax brackets, and mixed currencies.

## Code Structure

- Keep pure calculation logic in a separate module such as `calculator.py`; keep `app.py` focused on Streamlit UI, input widgets, and display code.
- Use explicit imports like `import constants` and `from calculator import ...` instead of wildcard/glob imports so Streamlit hot reloading behaves correctly. (Tests may use wildcard imports for convenience.)
- `progressive_tax` owns marginal tax-bracket calculation.
- `project_retirement` owns yearly projection logic and returns a Pandas dataframe.
- `account_summary` owns current-holdings rollups.
- `prepare_config` handles defaults for plans loaded from JSON and must remain backward compatible with older plans.
- Monetary values are converted to USD for calculations and converted to `display_currency` for output.

## Configuration Rules

- Monetary inputs must carry a currency code.
- Income is set per person; account balances and total return rates are set per account.
- Portfolio totals are derived from account balances; do not add a duplicate global portfolio input.
- Inflation, projection years, and starting year remain global assumptions.
- Tax brackets are selected per person from the code-defined `TAX_BRACKETS` presets. Do not make bracket rows user-editable.
- The current presets are US federal 2026 and Hong Kong salaries tax 2025/26; preserve their source currencies when converting thresholds.
- Default currencies are USD, HKD, and AUD.
- Exchange rates in `config["currencies"]` mean: one unit of the currency equals this many USD.
- The display currency must be selected from currencies present in the plan.
- Preserve JSON download/upload compatibility when changing the configuration shape.

## Testing

Tests are in `tests/test_calculator.py` and use pytest. Add or update focused tests for every calculation or configuration behavior change.

MANDATORY TDD RULE: do not change calculator logic before a failing regression test exists. If a feature or bug fix is requested, add or update the pytest case first, run the relevant test to confirm it fails for the expected reason, then implement the minimal fix, then rerun the relevant pytest tests to confirm the behavior.

This is not optional. A patch without a corresponding regression test is considered incomplete.

DO NOT try to "run tests" by manually executing Python code. You should instead add tests to the test suite so they can permanently track regressions.

Run the suite with:

```powershell
./.venv/Scripts/python -m pytest -q
```

Use pytest tests for smoke checks. Do not replace them with ad hoc `python -c` assertions, notebook cells, or other manual checks. If a behavior is being validated, it belongs in a test file, not in a one-off terminal command.

## Streamlit Session State Pitfalls

`app.py` uses a flattened-dict session state pattern: every widget key (e.g. `retirement_year`, `base_income_0`, `balance_0_0`) maps to a primitive value in `st.session_state`, and `config_from_session_state()` rebuilds the frozen `Config` from those keys on every rerun. This pattern is fragile. Future agents MUST follow these rules or the app will crash on rerun with confusing errors.

1. **Never pre-populate a widget key in `st.session_state` before declaring the widget with that key.** Streamlit will store its own value at that key when the widget renders, and any prior value you set (especially a `str`) is overwritten or mis-parsed on rerun. The exception is when you intentionally want to reset the widget, in which case you must `st.session_state.pop(key, None)` first.
2. **For widgets that take a `value=` parameter (sliders, selectboxes, number inputs), do not pass `value=` if the key already exists in `st.session_state`.** Streamlit raises a `StreamlitAPIException` (or logs a warning) when both are set. Pattern: read the saved value with `st.session_state.get(key)`, fall back to a default only when the key is absent, and pass that as `value=`.
3. **Always call `config_from_session_state(st.session_state)` at the top of `main()`, before any widget code that depends on it.** The first call may fail to find widget keys (first run), so the function must default missing keys to the constants in `constants.py` rather than raising.
4. **Type-strict keys: numeric widget keys must be stored and read as `int` or `float`, never as `str`.** `sync_session_state_from_config()` writes `str(...)` for human-readable display, but the canonical value the calculator reads must be numeric. If you mix types, downstream `int()`/`float()` calls crash. **Always use `_read_float()` and `_read_int()` helpers** from `app.py` — they handle empty strings (from text_input widgets when user clears the field) by falling back to defaults.
5. **When loading a JSON plan, clear all widget keys before re-seeding.** Use `widget_state_keys(config)` to enumerate keys, then `st.session_state.pop(key, None)` for each before calling `sync_session_state_from_config`. After clearing, call `st.rerun()` so widgets re-render with the new values.
6. **Do not mutate frozen dataclass fields anywhere in `app.py`.** If you need to update a value, rebuild the entire `Config` with `dataclasses.replace()` (or use `config_from_session_state()` to derive it from the UI) and reassign the local variable. Direct assignment raises `FrozenInstanceError` on rerun.

## Editing Guidelines

- Keep changes focused and preserve existing public helper names unless a change requires otherwise.
- Avoid unrelated formatting or refactoring.
- Do not commit changes or create branches unless explicitly requested.
- If dependencies change, update `requirements.txt`.
- Validate changed Python files for editor diagnostics and run the relevant pytest tests before finishing.
