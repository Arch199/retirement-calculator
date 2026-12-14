from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Mapping
from uuid import uuid4

import pandas as pd


def new_id(prefix: str) -> str:
    """Return a short unique identifier suitable for stable UI widget keys."""
    return f"{prefix}-{uuid4().hex[:8]}"


class TaxRegimeId(str, Enum):
    US_FEDERAL_2026 = "US federal 2026"
    HK_SALARIES_2025_26 = "Hong Kong salaries tax 2025/26"


class Phase(str, Enum):
    ACCUMULATION = "Accumulation"
    RETIREMENT = "Retirement"


class DisplayUnits(str, Enum):
    REAL = "real"
    NOMINAL = "nominal"


class RetirementWithdrawalStrategy(str, Enum):
    PER_PERSON = "per_person"
    TAX_OPTIMAL = "tax_optimal"


@dataclass(frozen=True)
class Assumptions:
    inflation_rate: float
    start_year: int
    retirement_year: int
    end_year: int


@dataclass(frozen=True)
class MonteCarloConfig:
    enabled: bool = False
    num_simulations: int = 500
    target_success_rate: float = 0.90
    seed: int = 42


@dataclass(frozen=True)
class Account:
    id: str
    name: str
    balance: float
    cost_basis: float
    currency: str
    return_rate_pre_retirement: float
    return_rate_post_retirement: float
    volatility_pre_retirement: float = 0.15
    volatility_post_retirement: float = 0.10
    contribution_percent: float = 1.0


@dataclass(frozen=True)
class Person:
    id: str
    name: str
    base_income: float
    base_income_currency: str
    annual_expense_pre_retirement: float
    annual_expense_post_retirement: float
    annual_expense_currency: str
    income_growth: float
    tax_regime: TaxRegimeId
    accounts: tuple[Account, ...]


@dataclass(frozen=True)
class RetirementPlan:
    assumptions: Assumptions
    display_currency: str
    display_units: DisplayUnits
    currencies: dict[str, float]
    people: tuple[Person, ...]
    monte_carlo: MonteCarloConfig = field(default_factory=MonteCarloConfig)
    retirement_withdrawal_strategy: RetirementWithdrawalStrategy = RetirementWithdrawalStrategy.PER_PERSON


@dataclass(frozen=True)
class YearlyResult:
    year: int
    phase: Phase
    portfolio: float
    gross_income: float
    expenses: float
    contributions: float
    gross_withdrawal: float
    income_tax: float
    capital_gains_tax: float
    total_tax: float
    shortfall: float
    balances_by_person: dict[str, float]
    balances_by_account: dict[str, float]


@dataclass(frozen=True)
class ProjectionResult:
    display_currency: str
    start_year: int
    inflation_rate: float
    yearly_results: tuple[YearlyResult, ...]
    year_money_runs_out: int | None

    def to_dataframe(
        self,
        display_units: DisplayUnits = DisplayUnits.REAL,
        group_by: str | None = None,
    ) -> pd.DataFrame:
        if group_by in {"Person", "Account"}:
            grouped_rows: list[dict[str, object]] = []
            for row in self.yearly_results:
                year_index = row.year - self.start_year
                balance_deflator = (
                    (1.0 + self.inflation_rate) ** (year_index + 1)
                    if display_units is DisplayUnits.REAL
                    else 1.0
                )
                groups = row.balances_by_person if group_by == "Person" else row.balances_by_account
                for group_label, balance in groups.items():
                    grouped_rows.append(
                        {
                            "Year": row.year,
                            "Phase": row.phase.value,
                            "Group": group_label,
                            "Portfolio": balance / balance_deflator,
                        }
                    )
            return pd.DataFrame(grouped_rows)

        rows: list[dict[str, object]] = []
        for row in self.yearly_results:
            year_index = row.year - self.start_year
            if display_units is DisplayUnits.REAL:
                cashflow_deflator = (1.0 + self.inflation_rate) ** year_index
                balance_deflator = (1.0 + self.inflation_rate) ** (year_index + 1)
            else:
                cashflow_deflator = 1.0
                balance_deflator = 1.0
            rows.append(
                {
                    "Year": row.year,
                    "Phase": row.phase.value,
                    "Portfolio": row.portfolio / balance_deflator,
                    "Gross income": row.gross_income / cashflow_deflator,
                    "Expenses": row.expenses / cashflow_deflator,
                    "Contributions": row.contributions / cashflow_deflator,
                    "Gross withdrawal": row.gross_withdrawal / cashflow_deflator,
                    "Income tax": row.income_tax / cashflow_deflator,
                    "Capital gains tax": row.capital_gains_tax / cashflow_deflator,
                    "Total tax": row.total_tax / cashflow_deflator,
                    "Shortfall": row.shortfall / cashflow_deflator,
                }
            )
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class MonteCarloResult:
    display_currency: str
    start_year: int
    inflation_rate: float
    years: tuple[int, ...]
    phases: tuple[Phase, ...]
    success_rate: float
    percentile_10: tuple[float, ...]
    percentile_25: tuple[float, ...]
    percentile_50: tuple[float, ...]
    percentile_75: tuple[float, ...]
    percentile_90: tuple[float, ...]
    depletion_years: tuple[int | None, ...]

    def to_percentile_dataframe(
        self,
        display_units: DisplayUnits = DisplayUnits.REAL,
    ) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for idx, year in enumerate(self.years):
            year_index = year - self.start_year
            balance_deflator = (
                (1.0 + self.inflation_rate) ** (year_index + 1)
                if display_units is DisplayUnits.REAL
                else 1.0
            )
            rows.append(
                {
                    "Year": year,
                    "Phase": self.phases[idx].value,
                    "P10": self.percentile_10[idx] / balance_deflator,
                    "P25": self.percentile_25[idx] / balance_deflator,
                    "P50": self.percentile_50[idx] / balance_deflator,
                    "P75": self.percentile_75[idx] / balance_deflator,
                    "P90": self.percentile_90[idx] / balance_deflator,
                }
            )
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class MaxExpenseByRetirementYearResult:
    display_currency: str
    start_year: int
    inflation_rate: float
    retirement_years: tuple[int, ...]
    max_annual_expenses_real: tuple[float | None, ...]
    configured_annual_expense_real: float
    target_success_rate: float | None = None

    def to_dataframe(
        self,
        display_units: DisplayUnits = DisplayUnits.REAL,
    ) -> pd.DataFrame:
        rows: list[dict[str, float | int]] = []
        for yr, max_real in zip(self.retirement_years, self.max_annual_expenses_real):
            factor = (
                (1.0 + self.inflation_rate) ** (yr - self.start_year)
                if display_units is DisplayUnits.NOMINAL
                else 1.0
            )
            rows.append(
                {
                    "Retirement year": yr,
                    "Max annual expense": math.nan if max_real is None else float(max_real) * factor,
                    "Configured annual expense": float(self.configured_annual_expense_real) * factor,
                }
            )
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class AccountSummaryRow:
    person_id: str
    account_id: str
    person_name: str
    account_name: str
    native_balance: float
    native_cost_basis: float
    currency: str
    balance_display: float
    unrealized_gain_display: float
    return_rate_pre_retirement: float
    return_rate_post_retirement: float
    volatility_pre_retirement: float
    volatility_post_retirement: float
    contribution_percent: float


def _require_rate(currency: str, rates: Mapping[str, float]) -> float:
    if currency not in rates:
        raise ValueError(f"Unknown currency '{currency}': no exchange rate configured.")
    rate = float(rates[currency])
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"Exchange rate for '{currency}' must be finite and positive (got {rate}).")
    return rate


def currency_to_usd(amount: float, currency: str, rates: Mapping[str, float]) -> float:
    rate = _require_rate(currency, rates)
    return float(amount) * rate


def usd_to_currency(amount_usd: float, currency: str, rates: Mapping[str, float]) -> float:
    rate = _require_rate(currency, rates)
    return float(amount_usd) / rate


def _regime_source_currency(regime: TaxRegimeId) -> str:
    if regime is TaxRegimeId.US_FEDERAL_2026:
        return "USD"
    if regime is TaxRegimeId.HK_SALARIES_2025_26:
        return "HKD"
    raise ValueError(f"Unsupported tax regime: {regime}")


def validate_plan(plan: RetirementPlan) -> list[str]:
    errors: list[str] = []

    if not plan.currencies:
        errors.append("Plan must define at least one currency exchange rate.")
    else:
        for code, rate in plan.currencies.items():
            if not code or not code.strip():
                errors.append("Currency codes must be non-empty.")
            elif not math.isfinite(rate) or rate <= 0.0:
                errors.append(f"Exchange rate for currency '{code}' must be positive (got {rate}).")

    if plan.display_currency not in plan.currencies:
        errors.append(f"Unknown display_currency '{plan.display_currency}': must exist in plan currencies.")

    assumptions = plan.assumptions
    if not math.isfinite(assumptions.inflation_rate) or assumptions.inflation_rate <= -1.0:
        errors.append("Inflation rate must be greater than -100%.")
    if assumptions.start_year > assumptions.retirement_year:
        errors.append(
            f"Start year ({assumptions.start_year}) cannot be after retirement year ({assumptions.retirement_year})."
        )
    if assumptions.retirement_year > assumptions.end_year:
        errors.append(
            f"Retirement year ({assumptions.retirement_year}) cannot be after end year ({assumptions.end_year})."
        )

    mc = plan.monte_carlo
    if mc.num_simulations < 1:
        errors.append("Monte Carlo num_simulations must be at least 1.")
    if not math.isfinite(mc.target_success_rate) or not (0.0 < mc.target_success_rate <= 1.0):
        errors.append("Monte Carlo target_success_rate must be in (0, 1].")

    if not plan.people:
        errors.append("Plan must include at least one person.")

    for person in plan.people:
        label = person.name.strip() or person.id
        if not math.isfinite(person.base_income) or person.base_income < 0.0:
            errors.append(f"{label}: base income must be non-negative.")
        if not math.isfinite(person.annual_expense_pre_retirement) or person.annual_expense_pre_retirement < 0.0:
            errors.append(f"{label}: pre-retirement expense must be non-negative.")
        if not math.isfinite(person.annual_expense_post_retirement) or person.annual_expense_post_retirement < 0.0:
            errors.append(f"{label}: post-retirement expense must be non-negative.")
        if not math.isfinite(person.income_growth) or person.income_growth <= -1.0:
            errors.append(f"{label}: income growth must be greater than -100%.")
        if person.base_income_currency not in plan.currencies:
            errors.append(f"{label}: unknown base income currency '{person.base_income_currency}'.")
        if person.annual_expense_currency not in plan.currencies:
            errors.append(f"{label}: unknown expense currency '{person.annual_expense_currency}'.")

        regime_currency = _regime_source_currency(person.tax_regime)
        if regime_currency not in plan.currencies:
            errors.append(
                f"{label}: tax regime '{person.tax_regime.value}' requires '{regime_currency}' in currencies."
            )

        for account in person.accounts:
            acc_label = account.name.strip() or account.id
            if not math.isfinite(account.balance) or account.balance < 0.0:
                errors.append(f"{label} / {acc_label}: balance must be non-negative.")
            if not math.isfinite(account.cost_basis) or account.cost_basis < 0.0:
                errors.append(f"{label} / {acc_label}: cost basis must be non-negative.")
            if account.currency not in plan.currencies:
                errors.append(f"{label} / {acc_label}: unknown currency '{account.currency}'.")
            if not math.isfinite(account.return_rate_pre_retirement) or account.return_rate_pre_retirement <= -1.0:
                errors.append(f"{label} / {acc_label}: pre-retirement return rate must be greater than -100%.")
            if not math.isfinite(account.return_rate_post_retirement) or account.return_rate_post_retirement <= -1.0:
                errors.append(f"{label} / {acc_label}: post-retirement return rate must be greater than -100%.")
            if not math.isfinite(account.volatility_pre_retirement) or account.volatility_pre_retirement < 0.0:
                errors.append(f"{label} / {acc_label}: pre-retirement volatility must be non-negative.")
            if not math.isfinite(account.volatility_post_retirement) or account.volatility_post_retirement < 0.0:
                errors.append(f"{label} / {acc_label}: post-retirement volatility must be non-negative.")
            if not math.isfinite(account.contribution_percent) or account.contribution_percent < 0.0:
                errors.append(f"{label} / {acc_label}: contribution percent must be non-negative.")

        if person.accounts:
            total_contrib = sum(account.contribution_percent for account in person.accounts)
            if not math.isclose(total_contrib, 1.0, rel_tol=0.0, abs_tol=1e-6):
                errors.append(
                    f"{label}: account contribution shares must sum to 100% (currently {total_contrib * 100:.2f}%)."
                )

    return errors
