# Retirement Calculator

A strongly typed Streamlit retirement calculator for modeling portfolio growth, household cash flows, tracked cost basis, progressive ordinary and capital gains taxes, mixed currencies, inflation-adjusted (real) vs. nominal outputs, and toggleable Monte Carlo sequence-of-returns simulation.

> Explicit user modeling decisions are recorded in [`DECISIONS.md`](DECISIONS.md).

## Features

- **Strongly typed core modules:** Domain dataclasses, enums, validation, tax presets, persistence, deterministic engine, and vectorized Monte Carlo engine are cleanly separated from the Streamlit UI.
- **Global timeline:** Single shared `start_year`, `retirement_year`, and `end_year` across all people in the plan, simulating `start_year` through `end_year` inclusive.
- **Cash-flow timing:**
  - Accumulation: existing balances earn annual returns first; salaries, income taxes, and pre-retirement expenses settle at year-end, with net household surpluses contributed at year-end (earning returns starting the next year) and household deficits drawn from the portfolio.
  - Retirement: monthly withdrawals balanced pro-rata across accounts, using either **Per-person (own accounts first)** (each person draws from their own accounts with spillover if empty) or **Tax-optimal (shared household)** (post-retirement only: fills expiring 0% capital-gains brackets first, then permanent 0%-CGT accounts, then lowest marginal capital-gains rate).
- **Taxable brokerage cost basis & capital gains tax:**
  - All accounts track cost basis (`cost_basis`). Only the realized gain fraction of withdrawals is subject to capital gains tax.
  - Withdrawals are mathematically grossed up so net cash received matches after-tax spending needs.
- **Built-in inflation-indexed tax presets:**
  - **US Federal 2026 (Single):** Includes the $16,100 standard deduction, ordinary income brackets (10%–37%), and stacked long-term capital gains brackets (0% / 15% / 20%).
  - **Hong Kong Salaries Tax 2025/26:** Includes the HKD 132,000 basic allowance, progressive brackets (2%–17%) capped by the two-tiered standard rate (15% up to HKD 5,000,000; 16% above), and 0% capital gains tax on withdrawals.
- **Nominal geometric-mean rate inputs with real/nominal output toggle:** All rate inputs are nominal total returns (geometric mean / CAGR, including reinvested dividends net of dividend tax/withholding drag); projected outputs default to today's (real) dollars with a sidebar toggle for nominal dollars.
- **Toggleable Monte Carlo simulation:** Seeded lognormal simulation with per-account pre/post-retirement volatilities, success rate, percentile fan chart (10th/25th/50th/75th/90th), and a target success-rate slider driving minimum required retirement portfolio, earliest safe retirement year, and maximum sustainable post-retirement expenses by retirement year.
- **Mixed currencies & JSON persistence:** USD, HKD, and AUD defaults (plus custom currencies), clean v2 JSON export/import, and automatic one-way migration from legacy v1 JSON plans.

## Code Structure

- `constants.py` — Default assumptions, currencies, UI bounds, Monte Carlo defaults, and `default_plan()`.
- `models.py` — Domain dataclasses, enums (`TaxRegimeId`, `Phase`, `DisplayUnits`), currency helpers, `validate_plan()`, and result dataframe formatting (`ProjectionResult`, `MonteCarloResult`, `MaxExpenseByRetirementYearResult`).
- `taxes.py` — `TAX_REGIMES`, ordinary income tax, stacked capital gains schedule, and exact piecewise-linear withdrawal gross-up solver.
- `persistence.py` — v2 JSON serialization/deserialization and one-way migration from legacy v1 plans.
- `calculator.py` — Deterministic projection engine, holdings rollups, `minimum_required_portfolio_at_retirement`, `minimum_safe_retirement_year`, and `maximum_post_retirement_expenses_by_retirement_year`.
- `monte_carlo.py` — Vectorized NumPy lognormal Monte Carlo simulation and target-success-rate solvers (`minimum_required_portfolio_at_retirement_mc`, `minimum_safe_retirement_year_mc`, `maximum_post_retirement_expenses_by_retirement_year_mc`).
- `app.py` — Streamlit UI, stable UUID widget state management, Altair charts, and formatted tables.

## Setup & Running

Use Python 3.12 (or 3.10+):

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

## Tests

Focused pytest suites live in `tests/`:
- `tests/test_persistence.py`
- `tests/test_taxes.py`
- `tests/test_calculator.py`
- `tests/test_monte_carlo.py`
- `tests/test_app.py`

Run all tests with:

```bash
./.venv/bin/python -m pytest -v
```
