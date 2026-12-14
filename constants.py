from __future__ import annotations

import models


SCHEMA_VERSION = 2

DEFAULT_CURRENCIES: dict[str, float] = {
    "USD": 1.0,
    "HKD": 0.128,
    "AUD": 0.66,
}

DEFAULT_CURRENCY = "HKD"
DEFAULT_TAX_REGIME = models.TaxRegimeId.HK_SALARIES_2025_26
DEFAULT_DISPLAY_UNITS = models.DisplayUnits.REAL
DEFAULT_RETIREMENT_WITHDRAWAL_STRATEGY = models.RetirementWithdrawalStrategy.PER_PERSON

DEFAULT_START_YEAR = 2026
DEFAULT_RETIREMENT_YEAR = 2046
DEFAULT_END_YEAR = 2086

DEFAULT_BALANCE = 1_000_000.0
DEFAULT_BASE_INCOME = 600_000.0
DEFAULT_ANNUAL_EXPENSE_PRE_RETIREMENT = 300_000.0
DEFAULT_ANNUAL_EXPENSE_POST_RETIREMENT = 300_000.0
DEFAULT_INCOME_GROWTH = 0.03
DEFAULT_INFLATION_RATE = 0.03
DEFAULT_RETURN_PRE_RETIREMENT = 0.06
DEFAULT_RETURN_POST_RETIREMENT = 0.04
DEFAULT_VOLATILITY_PRE_RETIREMENT = 0.15
DEFAULT_VOLATILITY_POST_RETIREMENT = 0.10
DEFAULT_CONTRIBUTION_PERCENT = 1.0
DEFAULT_ACCOUNT_NAME = "Taxable brokerage"

DEFAULT_MONTE_CARLO_SIMULATIONS = 500
DEFAULT_MONTE_CARLO_TARGET_SUCCESS_RATE = 0.90
DEFAULT_MONTE_CARLO_SEED = 42

UI_MIN_YEAR = 1900
UI_MAX_YEAR = 2200
UI_MIN_INFLATION = -0.50
UI_MAX_INFLATION = 0.50
UI_MIN_RATE = -0.99
UI_MAX_RATE = 2.00
UI_MIN_VOLATILITY = 0.0
UI_MAX_VOLATILITY = 1.0
UI_MIN_EXCHANGE_RATE = 0.000001
UI_MIN_SIMULATIONS = 50
UI_MAX_SIMULATIONS = 2000


def default_plan() -> models.RetirementPlan:
    return models.RetirementPlan(
        assumptions=models.Assumptions(
            inflation_rate=DEFAULT_INFLATION_RATE,
            start_year=DEFAULT_START_YEAR,
            retirement_year=DEFAULT_RETIREMENT_YEAR,
            end_year=DEFAULT_END_YEAR,
        ),
        display_currency=DEFAULT_CURRENCY,
        display_units=DEFAULT_DISPLAY_UNITS,
        currencies=dict(DEFAULT_CURRENCIES),
        people=(
            models.Person(
                id="person-1",
                name="Primary",
                base_income=DEFAULT_BASE_INCOME,
                base_income_currency=DEFAULT_CURRENCY,
                annual_expense_pre_retirement=DEFAULT_ANNUAL_EXPENSE_PRE_RETIREMENT,
                annual_expense_post_retirement=DEFAULT_ANNUAL_EXPENSE_POST_RETIREMENT,
                annual_expense_currency=DEFAULT_CURRENCY,
                income_growth=DEFAULT_INCOME_GROWTH,
                tax_regime=DEFAULT_TAX_REGIME,
                accounts=(
                    models.Account(
                        id="account-1",
                        name=DEFAULT_ACCOUNT_NAME,
                        balance=DEFAULT_BALANCE,
                        cost_basis=DEFAULT_BALANCE,
                        currency=DEFAULT_CURRENCY,
                        return_rate_pre_retirement=DEFAULT_RETURN_PRE_RETIREMENT,
                        return_rate_post_retirement=DEFAULT_RETURN_POST_RETIREMENT,
                        volatility_pre_retirement=DEFAULT_VOLATILITY_PRE_RETIREMENT,
                        volatility_post_retirement=DEFAULT_VOLATILITY_POST_RETIREMENT,
                        contribution_percent=DEFAULT_CONTRIBUTION_PERCENT,
                    ),
                ),
            ),
        ),
        monte_carlo=models.MonteCarloConfig(
            enabled=False,
            num_simulations=DEFAULT_MONTE_CARLO_SIMULATIONS,
            target_success_rate=DEFAULT_MONTE_CARLO_TARGET_SUCCESS_RATE,
            seed=DEFAULT_MONTE_CARLO_SEED,
        ),
        retirement_withdrawal_strategy=DEFAULT_RETIREMENT_WITHDRAWAL_STRATEGY,
    )