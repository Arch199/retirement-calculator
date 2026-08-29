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

## Assumptions and model behavior

This calculator uses a phased retirement model rather than a single lifetime cashflow model:

- Each person has a `current_age` and a `retirement_age`.
- A person is considered retired when their age is greater than or equal to `retirement_age`.
- The year is classified as:
  - `Accumulation` when nobody has retired yet,
  - `Transition` when at least one person is retired but not everyone is retired,
  - `Retirement` when everyone is retired.
- During the `Accumulation` phase, the portfolio is treated as a working portfolio, not a retirement drawdown portfolio. Salary income is modeled for people who are still working, taxes are applied to gross salary income before expenses are considered, and contributions are added to accounts. In this phase, `Income need` and `Withdrawal` remain zero because there are no retiree withdrawals yet; `Estimated tax` reflects working-year income tax instead.
- During the `Transition` and `Retirement` phases, only the retired population creates a spending need. The model computes `income_need` as the sum of annual expenses for people who are retired.
- `Withdrawal` is capped at the available portfolio and the retired-person expense need for that year.
- `Estimated tax` is the marginal tax on the retiree withdrawal amount in retirement, and on gross salary income during working years, using that person's selected tax-bracket preset.
- `Net cash need` is the withdrawal plus tax amount needed from the portfolio in that year.

## Calculation flow

The yearly projection follows this pattern:

1. Convert all account balances and income/expense values into USD using the configured exchange rates.
2. For each year, calculate each person's age and retirement state.
3. If nobody is retired yet:
   - working people earn income,
   - taxes are applied to gross salary income,
   - annual expenses reduce the remaining surplus,
   - the remaining surplus is split across each working person's accounts using that account's `contribution_percent` (a value between 0 and 1, with all of a person's accounts summing to 1; defaults to 1 when a single account is present),
   - the projection raises an error and the UI flags the person if their contribution rates do not sum to 1,
   - account returns are then applied to the portfolio.
4. Once at least one person is retired:
   - `income_need` becomes the total annual spending requirement of the retired people,
   - `withdrawal_need` is the smaller of the retired spending need and the current portfolio,
   - tax is estimated on the retiree withdrawal using the selected marginal tax bracket,
   - the portfolio is reduced proportionally across the person's accounts by the withdrawal plus tax.
5. All USD values are converted back to the configured display currency for reporting.

This means the calculator is designed to model contributions and growth during working years, then cash withdrawals and taxes after retirement starts.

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
