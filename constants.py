from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TaxBracket:
    up_to: float
    currency: str
    rate: float


# FIXME: Use TaxBracket class
TAX_BRACKETS = {
    "US federal 2026": [
        {"up_to": 12400.0, "currency": "USD", "rate": 0.10},
        {"up_to": 50400.0, "currency": "USD", "rate": 0.12},
        {"up_to": 105700.0, "currency": "USD", "rate": 0.22},
        {"up_to": 201775.0, "currency": "USD", "rate": 0.24},
        {"up_to": 256225.0, "currency": "USD", "rate": 0.32},
        {"up_to": 640600.0, "currency": "USD", "rate": 0.35},
        {"up_to": None, "currency": "USD", "rate": 0.37},
    ],
    "Hong Kong salaries tax 2025/26": [
        {"up_to": 50000.0, "currency": "HKD", "rate": 0.02},
        {"up_to": 100000.0, "currency": "HKD", "rate": 0.06},
        {"up_to": 150000.0, "currency": "HKD", "rate": 0.10},
        {"up_to": 200000.0, "currency": "HKD", "rate": 0.14},
        {"up_to": None, "currency": "HKD", "rate": 0.17},
    ],
}

# FIXME: Immutable dictionary, then we don't need deepcopy?
DEFAULT_CURRENCIES = {"USD": 1.0, "HKD": 0.128, "AUD": 0.66}
DEFAULT_TAX_BRACKET = "US federal 2026"
DEFAULT_CURRENCY = "HKD"
DEFAULT_START_YEAR = 2026
DEFAULT_RETIREMENT_YEAR = 2026 + 40  # Default retirement at age 65
DEFAULT_END_YEAR = 2026 + 65  # Default end at age 100
DEFAULT_PORTFOLIO = 250000.0
DEFAULT_BASE_INCOME = 60000.0
DEFAULT_ANNUAL_EXPENSE = 0.0
DEFAULT_INCOME_GROWTH = 0.03
DEFAULT_INFLATION_RATE = 0.03
DEFAULT_EXPECTED_RETURN = 0.06
DEFAULT_CONTRIBUTION_PERCENT = 1.0
DEFAULT_ACCOUNT_NAME = "Taxable brokerage"

UI_MIN_MONEY = 0.0
UI_MONEY_STEP = 1000.0
UI_PORTFOLIO_STEP = 5000.0
UI_PERCENT_STEP = 0.01
UI_MIN_RATE = -1.0
UI_MAX_RATE = 2.0
UI_MIN_PERCENT = 0.0
UI_MAX_PERCENT = 1.0
UI_MIN_INFLATION = -0.1
UI_MIN_YEAR = 1900
UI_MAX_YEAR = 2200
UI_MIN_EXCHANGE_RATE = 0.000001
UI_EXCHANGE_RATE_STEP = 0.01

# FIXME: Make a nice immutable dataclass for Config
def default_config() -> dict[str, Any]:
    return {
        "assumptions": {
            "inflation_rate": DEFAULT_INFLATION_RATE,
            "start_year": DEFAULT_START_YEAR,
            "retirement_year": DEFAULT_RETIREMENT_YEAR,
            "end_year": DEFAULT_END_YEAR,
        },
        "display_currency": DEFAULT_CURRENCY,
        "currencies": deepcopy(DEFAULT_CURRENCIES),
        "people": [
            {
                "name": "Primary",
                "base_income": DEFAULT_BASE_INCOME,
                "base_income_currency": DEFAULT_CURRENCY,
                "annual_expense": DEFAULT_ANNUAL_EXPENSE,
                "annual_expense_pre_retirement": DEFAULT_ANNUAL_EXPENSE,
                "annual_expense_post_retirement": DEFAULT_ANNUAL_EXPENSE,
                "annual_expense_currency": DEFAULT_CURRENCY,
                "income_growth": DEFAULT_INCOME_GROWTH,
                "tax_bracket": DEFAULT_TAX_BRACKET,
                "accounts": [
                    {
                        "name": DEFAULT_ACCOUNT_NAME,
                        "balance": DEFAULT_PORTFOLIO,
                        "currency": DEFAULT_CURRENCY,
                        "return_rate": DEFAULT_EXPECTED_RETURN,
                        "contribution_percent": DEFAULT_CONTRIBUTION_PERCENT,
                    }
                ],
            }
        ],
    }