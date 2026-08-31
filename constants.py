from __future__ import annotations

import json
from types import MappingProxyType
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "TaxBracket",
    "TaxSchedule",
    "TAX_BRACKETS",
    "DEFAULT_CURRENCIES",
    "DEFAULT_TAX_BRACKET",
    "DEFAULT_CURRENCY",
    "DEFAULT_START_YEAR",
    "DEFAULT_RETIREMENT_YEAR",
    "DEFAULT_END_YEAR",
    "Account",
    "Person",
    "Assumptions",
    "Config",
]


@dataclass(slots=True, frozen=True)
class TaxBracket:
    """Represents a single marginal tax bracket with an upper bound, currency, and rate."""
    up_to: float | None  # None represents infinity (no upper bound)
    currency: str
    rate: float


# Type alias for a list of tax brackets representing a complete tax schedule
TaxSchedule = list[TaxBracket]

TAX_BRACKETS: dict[str, TaxSchedule] = {
    "US federal 2026": [
        TaxBracket(up_to=12400.0, currency="USD", rate=0.10),
        TaxBracket(up_to=50400.0, currency="USD", rate=0.12),
        TaxBracket(up_to=105700.0, currency="USD", rate=0.22),
        TaxBracket(up_to=201775.0, currency="USD", rate=0.24),
        TaxBracket(up_to=256225.0, currency="USD", rate=0.32),
        TaxBracket(up_to=640600.0, currency="USD", rate=0.35),
        TaxBracket(up_to=None, currency="USD", rate=0.37),
    ],
    "Hong Kong salaries tax 2025/26": [
        TaxBracket(up_to=50000.0, currency="HKD", rate=0.02),
        TaxBracket(up_to=100000.0, currency="HKD", rate=0.06),
        TaxBracket(up_to=150000.0, currency="HKD", rate=0.10),
        TaxBracket(up_to=200000.0, currency="HKD", rate=0.14),
        TaxBracket(up_to=None, currency="HKD", rate=0.17),
    ],
}

# Immutable currency exchange rates (1 unit of currency = X USD)
DEFAULT_CURRENCIES: MappingProxyType[str, float] = MappingProxyType({
    "USD": 1.0,
    "HKD": 0.128,
    "AUD": 0.66,
})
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

@dataclass(slots=True, frozen=True)
class Account:
    """A single investment account owned by a person."""
    name: str
    balance: float
    currency: str
    return_rate_pre_retirement: float
    return_rate_post_retirement: float
    contribution_percent: float = DEFAULT_CONTRIBUTION_PERCENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "balance": self.balance,
            "currency": self.currency,
            "return_rate_pre_retirement": self.return_rate_pre_retirement,
            "return_rate_post_retirement": self.return_rate_post_retirement,
            "contribution_percent": self.contribution_percent,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Account:
        return_rate = float(data.get("return_rate", DEFAULT_EXPECTED_RETURN))
        return cls(
            name=str(data.get("name", DEFAULT_ACCOUNT_NAME)),
            balance=float(data.get("balance", DEFAULT_PORTFOLIO)),
            currency=str(data.get("currency", DEFAULT_CURRENCY)),
            return_rate_pre_retirement=float(data.get("return_rate_pre_retirement", data.get("pre_retirement_return_rate", return_rate))),
            return_rate_post_retirement=float(data.get("return_rate_post_retirement", data.get("post_retirement_return_rate", data.get("return_rate_pre_retirement", return_rate)))),
            contribution_percent=float(data.get("contribution_percent", DEFAULT_CONTRIBUTION_PERCENT)),
        )


@dataclass(slots=True, frozen=True)
class Person:
    """A person in the retirement plan with their own income, expenses, and accounts."""
    name: str
    base_income: float
    base_income_currency: str
    annual_expense_pre_retirement: float
    annual_expense_post_retirement: float
    annual_expense_currency: str
    income_growth: float
    tax_bracket: str
    accounts: list[Account] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "base_income": self.base_income,
            "base_income_currency": self.base_income_currency,
            "annual_expense_pre_retirement": self.annual_expense_pre_retirement,
            "annual_expense_post_retirement": self.annual_expense_post_retirement,
            "annual_expense_currency": self.annual_expense_currency,
            "income_growth": self.income_growth,
            "tax_bracket": self.tax_bracket,
            "accounts": [account.to_dict() for account in self.accounts],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Person:
        return cls(
            name=str(data.get("name", "Primary")),
            base_income=float(data.get("base_income", DEFAULT_BASE_INCOME)),
            base_income_currency=str(data.get("base_income_currency", DEFAULT_CURRENCY)),
            annual_expense_pre_retirement=float(data.get("annual_expense_pre_retirement", data.get("annual_expense", DEFAULT_ANNUAL_EXPENSE))),
            annual_expense_post_retirement=float(data.get("annual_expense_post_retirement", data.get("annual_expense", DEFAULT_ANNUAL_EXPENSE))),
            annual_expense_currency=str(data.get("annual_expense_currency", data.get("base_income_currency", DEFAULT_CURRENCY))),
            income_growth=float(data.get("income_growth", DEFAULT_INCOME_GROWTH)),
            tax_bracket=str(data.get("tax_bracket", DEFAULT_TAX_BRACKET)),
            accounts=[Account.from_dict(account) for account in data.get("accounts", [])],
        )

@dataclass(slots=True, frozen=True)
class Assumptions:
    """Global assumptions that apply to the whole plan."""
    inflation_rate: float
    start_year: int
    retirement_year: int
    end_year: int

    def __post_init__(self) -> None:
        """Validate that start_year <= retirement_year <= end_year holds."""
        if not (self.start_year <= self.retirement_year <= self.end_year):
            raise ValueError(
                f"Year order must satisfy start_year <= retirement_year <= end_year, "
                f"got start_year={self.start_year}, retirement_year={self.retirement_year}, end_year={self.end_year}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "inflation_rate": self.inflation_rate,
            "start_year": self.start_year,
            "retirement_year": self.retirement_year,
            "end_year": self.end_year,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Assumptions:
        return cls(
            inflation_rate=float(data.get("inflation_rate", DEFAULT_INFLATION_RATE)),
            start_year=int(data.get("start_year", DEFAULT_START_YEAR)),
            retirement_year=int(data.get("retirement_year", DEFAULT_RETIREMENT_YEAR)),
            end_year=int(data.get("end_year", DEFAULT_END_YEAR)),
        )


@dataclass(slots=True, frozen=True)
class Config:
    """A complete retirement plan configuration."""
    assumptions: Assumptions
    display_currency: str
    currencies: dict[str, float]
    people: list[Person]

    def to_dict(self) -> dict[str, Any]:
        return {
            "assumptions": self.assumptions.to_dict(),
            "display_currency": self.display_currency,
            "currencies": dict(self.currencies),
            "people": [person.to_dict() for person in self.people],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        return cls(
            assumptions=Assumptions.from_dict(data.get("assumptions", {})),
            display_currency=str(data.get("display_currency", DEFAULT_CURRENCY)),
            currencies={str(k): float(v) for k, v in data.get("currencies", {}).items()},
            people=[Person.from_dict(person) for person in data.get("people", [])],
        )

    @classmethod
    def from_json(cls, json_str: str) -> Config:
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def coerce(cls, value: Config | dict[str, Any]) -> Config:
        """Normalize a value to Config. Handles both Config instances and dicts."""
        if isinstance(value, cls):
            return value
        return cls.from_dict(value)  # type: ignore[arg-type]

    @classmethod
    def default(cls) -> Config:
        """Create a default Config with sensible values."""
        return cls(
            assumptions=Assumptions(
                inflation_rate=DEFAULT_INFLATION_RATE,
                start_year=DEFAULT_START_YEAR,
                retirement_year=DEFAULT_RETIREMENT_YEAR,
                end_year=DEFAULT_END_YEAR,
            ),
            display_currency=DEFAULT_CURRENCY,
            currencies=dict(DEFAULT_CURRENCIES),
            people=[
                Person(
                    name="Primary",
                    base_income=DEFAULT_BASE_INCOME,
                    base_income_currency=DEFAULT_CURRENCY,
                    annual_expense_pre_retirement=DEFAULT_ANNUAL_EXPENSE,
                    annual_expense_post_retirement=DEFAULT_ANNUAL_EXPENSE,
                    annual_expense_currency=DEFAULT_CURRENCY,
                    income_growth=DEFAULT_INCOME_GROWTH,
                    tax_bracket=DEFAULT_TAX_BRACKET,
                    accounts=[
                        Account(
                            name=DEFAULT_ACCOUNT_NAME,
                            balance=DEFAULT_PORTFOLIO,
                            currency=DEFAULT_CURRENCY,
                            return_rate_pre_retirement=DEFAULT_EXPECTED_RETURN,
                            return_rate_post_retirement=DEFAULT_EXPECTED_RETURN,
                            contribution_percent=DEFAULT_CONTRIBUTION_PERCENT,
                        )
                    ],
                )
            ],
        )

