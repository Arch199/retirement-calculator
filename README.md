# Retirement Calculator

A configurable Streamlit retirement calculator for modeling portfolio growth, income needs, inflation, dividends, withdrawals, and progressive taxes across multiple people, accounts, and currencies.

## Features

- Sidebar assumptions for portfolio, income, extra income, dividend yield, inflation, expected return, projection years, and starting year.
- Multiple people with an independent tax-bracket preset selection.
- Code-defined US federal 2026 and Hong Kong salaries tax 2025/26 brackets.
- Multiple accounts per person with independent balances, currencies, and expected returns.
- Progressive marginal tax calculation.
- Exchange-rate inputs for currencies used by the plan.
- Display-currency selector for metrics, charts, projections, and rollups.
- JSON plan download and upload.
- Rollups by person and account.
- Year-by-year Pandas dataframe and portfolio line chart.

## Setup

Use Python 3.10 or newer.

```powershell
python -m pip install -r requirements.txt
```

Start the app:

```powershell
python -m streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## Using The Calculator

1. Set the plan assumptions in the sidebar.
2. Choose a currency for each monetary input.
3. Edit exchange rates in the sidebar. Rates are defined as USD value for one unit of each currency.
4. Choose the currency used to display metrics, charts, and tables.
5. Add people, choose a tax-bracket preset for each person, and add accounts in the main panel.
6. Download the plan as JSON to save it, or upload a previously saved JSON plan.

The projection converts all monetary values to a common USD calculation basis, applies each account's return independently, calculates taxes using the relevant person's brackets, and converts results into the selected display currency.

## JSON Plans

Plans contain three main sections:

- `assumptions`: global projection settings and currencies for monetary assumptions.
- `currencies`: exchange rates relative to USD.
- `people`: people, their selected tax-bracket preset, and their accounts.

Account balances and monetary assumptions include a `currency` field. Tax thresholds are defined in code by preset and converted from their source currency during projection. The default currencies are USD, HKD, and AUD. Older plans without currency fields or a tax-bracket preset are treated as USD and US federal 2026 when loaded.

## Tests

Behavioral checks live in `tests/test_calculator.py` and cover progressive tax brackets, projection horizons, portfolio scaling, independent account returns, and mixed-currency conversion.

Run them with pytest:

```powershell
python -m pytest -q
```

Do not use ad hoc manual assertions as a substitute for the test suite.
