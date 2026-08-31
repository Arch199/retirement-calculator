from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pandas as pd

import constants
from constants import Account, Assumptions, Config, Person, TaxBracket, TaxSchedule

__all__ = [
    "progressive_tax",
    "prepare_config",
    "person_contribution_allocation_error",
    "contribution_allocation_errors",
    "to_usd",
    "from_usd",
    "project_retirement",
    "account_summary",
    "year_money_runs_out",
    "minimum_required_portfolio_size",
    "minimum_safe_retirement_year",
]


def progressive_tax(income: float, brackets: TaxSchedule) -> float:
    """Return tax for income using ordered upper bounds and marginal rates."""
    taxable = max(0.0, income)
    tax = 0.0
    lower_bound = 0.0
    for bracket in sorted(brackets, key=lambda item: float("inf") if item.up_to is None else item.up_to):
        upper_bound = float("inf") if bracket.up_to is None else max(lower_bound, float(bracket.up_to))
        portion = max(0.0, min(taxable, upper_bound) - lower_bound)
        tax += portion * float(bracket.rate)
        lower_bound = upper_bound
        if taxable <= upper_bound:
            break
    return tax


def prepare_config(config: Config) -> Config:
    """
    Ensure Config is valid: clamp year order and fix invalid tax brackets.
    Uses functional updates (replace) to avoid mutating frozen dataclasses.
    """
    assumptions = config.assumptions
    # Clamp so the order start_year <= retirement_year <= end_year holds.
    # Since Assumptions validates on construction, we rebuild if clamping is needed.
    clamped = False
    new_retirement = assumptions.retirement_year
    new_end = assumptions.end_year
    if assumptions.retirement_year < assumptions.start_year:
        new_retirement = assumptions.start_year
        clamped = True
    if assumptions.end_year < new_retirement:
        new_end = new_retirement
        clamped = True
    # Fix invalid tax brackets
    new_people = []
    needs_fix = False
    for person in config.people:
        if person.tax_bracket not in constants.TAX_BRACKETS:
            new_people.append(replace(person, tax_bracket=constants.DEFAULT_TAX_BRACKET))
            needs_fix = True
        else:
            new_people.append(person)
    if not clamped and not needs_fix:
        return config
    if clamped:
        new_assumptions = replace(assumptions, retirement_year=new_retirement, end_year=new_end)
        return replace(config, assumptions=new_assumptions, people=new_people)
    return replace(config, people=new_people)


def person_contribution_allocation_error(person: Person) -> str | None:
    """Return an error if this person's account contribution rates do not sum to 1."""
    if not person.accounts:
        return None
    total = sum(account.contribution_percent for account in person.accounts)
    if math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return None
    return f"{person.name}: contribution rates must sum to 1 (currently {format(total, '.10g')})."


def contribution_allocation_errors(config: Config) -> list[str]:
    """Return a message per person whose account contribution rates do not sum to 1."""
    prepare_config(config)
    return [error for person in config.people if (error := person_contribution_allocation_error(person))]


def to_usd(value: float, currency: str, rates: dict[str, float]) -> float:
    return value * float(rates.get(currency, 1.0))


def from_usd(value: float, currency: str, rates: dict[str, float]) -> float:
    rate = float(rates.get(currency, 1.0))
    return value / rate if rate else 0.0


def project_retirement(config: Config, group_by: str | None = None) -> pd.DataFrame:
    """Project retirement balances over time and return a DataFrame."""
    prepare_config(config)
    allocation_errors = contribution_allocation_errors(config)
    if allocation_errors:
        raise ValueError(" ".join(allocation_errors))
    assumptions = config.assumptions
    people = config.people
    rates = config.currencies
    display_currency = config.display_currency
    start_year = assumptions.start_year
    retirement_year = assumptions.retirement_year
    end_year = assumptions.end_year
    projection_years = max(0, end_year - start_year)
    account_state: list[dict[str, Any]] = [
        {
            "person": person.name,
            "account": account.name,
            "balance": to_usd(account.balance, account.currency, rates),
            "return_rate_pre_retirement": account.return_rate_pre_retirement,
            "return_rate_post_retirement": account.return_rate_post_retirement,
            "contribution_percent": account.contribution_percent,
        }
        for person in people
        for account in person.accounts
    ]
    rows: list[dict[str, Any]] = []
    portfolio = sum(item["balance"] for item in account_state)

    for year_index in range(projection_years + 1):
        year = start_year + year_index
        inflation_factor = (1 + assumptions.inflation_rate) ** year_index
        all_retired = year >= retirement_year
        any_retired = all_retired  # global retirement applies to everyone at once
        contributions = 0.0
        person_income = {
            person.name: to_usd(person.base_income, person.base_income_currency, rates)
            * ((1 + person.income_growth) ** year_index)
            for person in people
        }
        person_expense = {
            person.name: to_usd(
                person.annual_expense_post_retirement if all_retired else person.annual_expense_pre_retirement,
                person.annual_expense_currency,
                rates,
            ) * inflation_factor
            for person in people
        }
        income_need = sum(person_expense.values()) if all_retired else 0.0
        withdrawal_need = 0.0
        taxes = 0.0
        if year_index > 0:
            if not all_retired:
                for person in people:
                    annual_income = person_income[person.name]
                    annual_expense = to_usd(person.annual_expense_pre_retirement, person.annual_expense_currency, rates) * inflation_factor
                    brackets = [
                        TaxBracket(
                            up_to=None if bracket.up_to is None else to_usd(bracket.up_to, bracket.currency, rates) * inflation_factor,
                            currency=bracket.currency,
                            rate=bracket.rate,
                        )
                        for bracket in constants.TAX_BRACKETS[person.tax_bracket]
                    ]
                    person_tax = progressive_tax(max(0.0, annual_income), brackets)
                    person_contribution = max(0.0, annual_income - annual_expense - person_tax)
                    person_accounts = [item for item in account_state if item["person"] == person.name]
                    for item in person_accounts:
                        item["balance"] += person_contribution * item["contribution_percent"]
                    contributions += person_contribution
                    taxes += person_tax
            for item in account_state:
                rate = item["return_rate_post_retirement"] if all_retired else item["return_rate_pre_retirement"]
                item["balance"] *= 1 + rate
            portfolio = sum(item["balance"] for item in account_state)
            if any_retired:
                withdrawal_need = min(income_need, portfolio)
                for person in people:
                    person_share = person_expense[person.name] / income_need if income_need else 0.0
                    person_withdrawal = withdrawal_need * person_share
                    brackets = [
                        TaxBracket(
                            up_to=None if bracket.up_to is None else to_usd(bracket.up_to, bracket.currency, rates) * inflation_factor,
                            currency=bracket.currency,
                            rate=bracket.rate,
                        )
                        for bracket in constants.TAX_BRACKETS[person.tax_bracket]
                    ]
                    taxes += progressive_tax(person_withdrawal, brackets)
                withdrawal_with_tax = min(portfolio, withdrawal_need + taxes)
                for item in account_state:
                    share = item["balance"] / portfolio if portfolio else 0.0
                    item["balance"] = max(0.0, item["balance"] - withdrawal_with_tax * share)
                portfolio = sum(item["balance"] for item in account_state)
        row = {
            "Year": year,
            "Phase": "Retirement" if all_retired else "Accumulation",
            "Portfolio": from_usd(portfolio, display_currency, rates),
            "Contributions": from_usd(contributions, display_currency, rates),
            "Income need": from_usd(income_need, display_currency, rates),
            "Withdrawal": from_usd(withdrawal_need, display_currency, rates),
            "Estimated tax": from_usd(taxes, display_currency, rates),
            "Net cash need": from_usd(withdrawal_need + taxes, display_currency, rates),
        }
        rows.append(row)
        if group_by in {"Person", "Account"}:
            grouped_balances: dict[str, float] = {}
            for item in account_state:
                group = item["person"] if group_by == "Person" else item["account"]
                grouped_balances[group] = grouped_balances.get(group, 0.0) + item["balance"]
            row["Groups"] = grouped_balances

    frame = pd.DataFrame(rows)
    if group_by in {"Person", "Account"}:
        grouped_rows = []
        for row in rows:
            for group, balance in row.pop("Groups", {}).items():
                grouped_rows.append(
                    {
                        "Year": row["Year"],
                        "Phase": row["Phase"],
                        "Group": group,
                        "Portfolio": from_usd(balance, display_currency, rates),
                    }
                )
        return pd.DataFrame(grouped_rows)
    return frame


def account_summary(config: Config) -> pd.DataFrame:
    """Return a dataframe of current account holdings."""
    prepare_config(config)
    rates = config.currencies
    display_currency = config.display_currency
    rows = []
    for person in config.people:
        for account in person.accounts:
            rows.append(
                {
                    "Person": person.name,
                    "Account": account.name,
                    "Balance": from_usd(to_usd(account.balance, account.currency, rates), display_currency, rates),
                    "Currency": account.currency,
                    "Return rate": account.return_rate_pre_retirement,
                    "Post-retirement return rate": account.return_rate_post_retirement,
                }
            )
    return pd.DataFrame(rows)


def year_money_runs_out(projection: pd.DataFrame) -> int | None:
    """Return the year when portfolio first reaches zero or negative, or None if it never happens."""
    for _, row in projection.iterrows():
        if row["Portfolio"] <= 0:
            return int(row["Year"])
    return None


def minimum_required_portfolio_size(config: Config) -> float:
    """
    Return the portfolio size at the earliest retirement year that is safe
    (i.e. the earliest year at which the overall portfolio projection does not
    run out of money before the plan's end year). If the portfolio is already
    large enough to survive retirement at the start year, return the current
    portfolio size.
    """
    prepare_config(config)
    holdings = account_summary(config)
    current_total = float(holdings["Balance"].sum()) if not holdings.empty else 0.0
    if contribution_allocation_errors(config):
        return current_total
    safe_year, safe_value = minimum_safe_retirement_year(config)
    if safe_year is None:
        return current_total
    return safe_value


def minimum_safe_retirement_year(config: Config) -> tuple[int | None, float]:
    """
    Return the earliest retirement year at which the overall portfolio
    projection does not run out of money before the plan's end year, along
    with the portfolio size at that year. If the portfolio is already large
    enough to survive retirement at the start year, return (None, current_total).
    If no safe retirement year exists, return (None, current_total).
    """
    prepare_config(config)
    holdings = account_summary(config)
    current_total = float(holdings["Balance"].sum()) if not holdings.empty else 0.0
    if contribution_allocation_errors(config):
        return None, current_total
    start_year = config.assumptions.start_year
    end_year = config.assumptions.end_year
    if end_year <= start_year:
        return None, current_total

    # Test immediate retirement (retirement_year = start_year)
    immediate_config = replace(
        config,
        assumptions=replace(config.assumptions, retirement_year=start_year)
    )
    try:
        immediate_projection = project_retirement(immediate_config)
    except (ValueError, KeyError):
        return None, current_total
    if year_money_runs_out(immediate_projection) is None:
        return None, current_total

    # Search from start_year + 1 to end_year for the earliest safe retirement year.
    for candidate in range(start_year + 1, end_year + 1):
        test_config = replace(
            config,
            assumptions=replace(config.assumptions, retirement_year=candidate)
        )
        try:
            projection = project_retirement(test_config)
        except (ValueError, KeyError):
            return None, current_total
        if year_money_runs_out(projection) is None:
            target_row = projection[projection["Year"] == candidate]
            value = float(target_row.iloc[0]["Portfolio"]) if not target_row.empty else float(projection.iloc[0]["Portfolio"])
            return candidate, value
    return None, current_total
