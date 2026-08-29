# Retirement Calculator

A configurable Streamlit retirement calculator for modeling portfolio growth, income needs, inflation, dividends, withdrawals, and progressive taxes across multiple people, accounts, and currencies.

## Features

- Global assumptions for inflation, projection years, and starting year.
- Accumulation, transition, and retirement phases based on each person's current and retirement age.
- Multiple people with an independent tax-bracket preset selection.
- Code-defined US federal 2026 and Hong Kong salaries tax 2025/26 brackets.
- Multiple people with independent income values and currencies.
- Multiple accounts per person with independent balances, currencies, and total return rates.
- Progressive marginal tax calculation.
- Exchange-rate inputs for currencies used by the plan.
- Display-currency selector for metrics, charts, projections, and rollups.
- JSON plan download and upload.
- Rollups by person and account.
- Projection charts and tables can be grouped overall, by person, or by account.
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

1. Set global inflation and projection assumptions in the sidebar.
2. Enter income for each person and choose its currency.
3. Edit exchange rates in the sidebar. Rates are defined as USD value for one unit of each currency.
4. Choose the currency used to display metrics, charts, and tables.
5. Add people, set each person's current and retirement age, choose a tax-bracket preset, and add accounts with balances and return rates in the main panel.
6. Download the plan as JSON to save it, or upload a previously saved JSON plan.

The portfolio total is derived from account balances. During accumulation, account return rates and person contributions grow the portfolio. During retirement, contributions stop and person income needs drive withdrawals and taxes. All monetary values are converted to a common USD calculation basis and results are converted into the selected display currency. New plans use HKD as the default input and display currency.

## JSON Plans

Plans contain three main sections:

- `assumptions`: global projection settings.
- `currencies`: exchange rates relative to USD.
- `people`: people, their selected tax-bracket preset, and their accounts.

Account balances and person income values include a `currency` field. Account returns are stored as `return_rate`. Tax thresholds are defined in code by preset and converted from their source currency during projection. The supported default currencies are USD, HKD, and AUD, with HKD selected by default. Older plans with global income, portfolio, or account `return` fields are migrated when loaded; missing currencies default to USD and missing tax presets default to US federal 2026.

## Tests

Behavioral checks live in `tests/test_calculator.py` and cover progressive tax brackets, projection horizons, portfolio scaling, independent account returns, and mixed-currency conversion.

Run them with pytest:

```powershell
python -m pytest -q
```

Do not use ad hoc manual assertions as a substitute for the test suite.
