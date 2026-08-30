from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import pandas as pd

import constants


def progressive_tax(income: float, brackets: list[dict[str, Any]]) -> float:
    """Return tax for income using ordered upper bounds and marginal rates."""
    taxable = max(0.0, income)
    tax = 0.0
    lower_bound = 0.0
    for bracket in sorted(brackets, key=lambda item: float("inf") if item["up_to"] is None else item["up_to"]):
        upper_bound = float("inf") if bracket["up_to"] is None else max(lower_bound, float(bracket["up_to"]))
        portion = max(0.0, min(taxable, upper_bound) - lower_bound)
        tax += portion * float(bracket["rate"])
        lower_bound = upper_bound
        if taxable <= upper_bound:
            break
    return tax


def prepare_config(config: dict[str, Any]) -> dict[str, Any]:
    """Fill currency defaults so older saved plans remain loadable."""
    config.setdefault("currencies", deepcopy(constants.DEFAULT_CURRENCIES))
    for code, rate in constants.DEFAULT_CURRENCIES.items():
        config["currencies"].setdefault(code, rate)
    config.setdefault("display_currency", constants.DEFAULT_CURRENCY)
    assumptions = config.setdefault("assumptions", {})
    legacy_current_age = assumptions.get("current_age", constants.DEFAULT_CURRENT_AGE)
    legacy_retirement_age = assumptions.get("retirement_age", constants.DEFAULT_RETIREMENT_AGE)
    legacy_base = assumptions.get("base_income", constants.DEFAULT_BASE_INCOME)
    legacy_base_currency = assumptions.get("base_income_currency", constants.DEFAULT_CURRENCY)
    legacy_expense = assumptions.get("annual_expense", constants.DEFAULT_ANNUAL_EXPENSE)
    legacy_expense_currency = assumptions.get("annual_expense_currency", constants.DEFAULT_CURRENCY)
    min_person_age = min((int(person.get("current_age", legacy_current_age)) for person in config.get("people", [])), default=legacy_current_age)
    if "life_expectancy" in assumptions:
        assumptions["life_expectancy"] = int(max(min_person_age, float(assumptions["life_expectancy"])))
        assumptions["years"] = max(0, assumptions["life_expectancy"] - min_person_age)
    else:
        assumptions["years"] = max(0, int(assumptions.get("years", constants.DEFAULT_PROJECTION_YEARS)))
        assumptions["life_expectancy"] = min_person_age + assumptions["years"]
    for person_index, person in enumerate(config["people"]):
        person.setdefault("current_age", legacy_current_age)
        if "base_income" not in person:
            person["base_income"] = legacy_base if person_index == 0 else constants.DEFAULT_BASE_INCOME
        person.setdefault("base_income_currency", legacy_base_currency)
        person.setdefault("annual_expense", legacy_expense)
        legacy_expense_value = person.get("annual_expense")
        if legacy_expense_value is not None:
            if "annual_expense_pre_retirement" not in person or float(person.get("annual_expense_pre_retirement", 0.0)) == 0.0:
                person["annual_expense_pre_retirement"] = float(legacy_expense_value)
            if "annual_expense_post_retirement" not in person or float(person.get("annual_expense_post_retirement", 0.0)) == 0.0:
                person["annual_expense_post_retirement"] = float(legacy_expense_value)
        person.setdefault("annual_expense_pre_retirement", person.get("annual_expense", legacy_expense))
        person.setdefault("annual_expense_post_retirement", person.get("annual_expense", legacy_expense))
        person.setdefault("annual_expense_currency", legacy_expense_currency)
        person.setdefault("income_growth", constants.DEFAULT_INCOME_GROWTH)
        person.setdefault("retirement_age", legacy_retirement_age)
        person.setdefault("tax_bracket", constants.DEFAULT_TAX_BRACKET)
        if person["tax_bracket"] not in constants.TAX_BRACKETS:
            person["tax_bracket"] = constants.DEFAULT_TAX_BRACKET
        for account in person["accounts"]:
            account.setdefault("currency", constants.DEFAULT_CURRENCY)
            legacy_return_rate = account.get("return_rate")
            if legacy_return_rate is not None and (
                "return_rate_pre_retirement" not in account
                or float(account.get("return_rate_pre_retirement", constants.DEFAULT_EXPECTED_RETURN)) == constants.DEFAULT_EXPECTED_RETURN
            ):
                account["return_rate_pre_retirement"] = float(legacy_return_rate)
            if legacy_return_rate is not None and (
                "return_rate_post_retirement" not in account
                or float(account.get("return_rate_post_retirement", constants.DEFAULT_EXPECTED_RETURN)) == constants.DEFAULT_EXPECTED_RETURN
            ):
                account["return_rate_post_retirement"] = float(legacy_return_rate)
            account.setdefault("return_rate_pre_retirement", account.get("pre_retirement_return_rate", legacy_return_rate if legacy_return_rate is not None else constants.DEFAULT_EXPECTED_RETURN))
            account.setdefault("return_rate_post_retirement", account.get("post_retirement_return_rate", account.get("return_rate_pre_retirement", legacy_return_rate if legacy_return_rate is not None else constants.DEFAULT_EXPECTED_RETURN)))
            account["return_rate"] = account.get("return_rate_pre_retirement", legacy_return_rate if legacy_return_rate is not None else constants.DEFAULT_EXPECTED_RETURN)
            account.setdefault("contribution_percent", constants.DEFAULT_CONTRIBUTION_PERCENT)
    return config


def person_contribution_allocation_error(person: dict[str, Any]) -> str | None:
    """Return an error if this person's account contribution rates do not sum to 1."""
    accounts = person.get("accounts", [])
    if not accounts:
        return None
    total = sum(float(account.get("contribution_percent", constants.DEFAULT_CONTRIBUTION_PERCENT)) for account in accounts)
    if math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return None
    return f"{person.get('name', 'This person')}: contribution rates must sum to 1 (currently {format(total, '.10g')})."


def contribution_allocation_errors(config: dict[str, Any]) -> list[str]:
    """Return a message per person whose account contribution rates do not sum to 1."""
    prepare_config(config)
    return [error for person in config.get("people", []) if (error := person_contribution_allocation_error(person))]


def to_usd(value: float, currency: str, rates: dict[str, float]) -> float:
    return value * float(rates.get(currency, 1.0))


def from_usd(value: float, currency: str, rates: dict[str, float]) -> float:
    rate = float(rates.get(currency, 1.0))
    return value / rate if rate else 0.0


def project_retirement(config: dict[str, Any], group_by: str | None = None) -> pd.DataFrame:
    prepare_config(config)
    allocation_errors = contribution_allocation_errors(config)
    if allocation_errors:
        raise ValueError(" ".join(allocation_errors))
    assumptions = config["assumptions"]
    people = config["people"]
    rates = config["currencies"]
    display_currency = config["display_currency"]
    projection_years = max(0, int(assumptions["years"]))
    account_state = [
        {
            "person": person["name"],
            "account": account["name"],
            "balance": to_usd(float(account["balance"]), account["currency"], rates),
            "return_rate_pre_retirement": float(account.get("return_rate_pre_retirement", account.get("return_rate", constants.DEFAULT_EXPECTED_RETURN))),
            "return_rate_post_retirement": float(account.get("return_rate_post_retirement", account.get("return_rate_pre_retirement", account.get("return_rate", constants.DEFAULT_EXPECTED_RETURN)))),
            "contribution_percent": float(account.get("contribution_percent", constants.DEFAULT_CONTRIBUTION_PERCENT)),
        }
        for person in people
        for account in person["accounts"]
    ]
    rows: list[dict[str, Any]] = []
    portfolio = sum(item["balance"] for item in account_state)

    for year_index in range(projection_years + 1):
        year = int(assumptions["starting_year"]) + year_index
        inflation_factor = (1 + float(assumptions["inflation_rate"])) ** year_index
        retired_people = {
            person["name"]: int(person["current_age"]) + year_index >= int(person["retirement_age"])
            for person in people
        }
        all_retired = all(retired_people.values()) if people else False
        any_retired = any(retired_people.values())
        contributions = 0.0
        person_income = {
            person["name"]: to_usd(float(person["base_income"]), person["base_income_currency"], rates)
            * ((1 + float(person.get("income_growth", 0.0))) ** year_index)
            for person in people
        }
        person_expense = {
            person["name"]: to_usd(float(person.get("annual_expense_post_retirement" if retired_people[person["name"]] else "annual_expense_pre_retirement", person.get("annual_expense", 0.0))), person.get("annual_expense_currency", person["base_income_currency"]), rates) * inflation_factor
            for person in people
        }
        income_need = sum(person_expense[name] for name, retired in retired_people.items() if retired)
        withdrawal_need = 0.0
        taxes = 0.0
        if year_index > 0:
            if not all_retired:
                for person in people:
                    if retired_people[person["name"]]:
                        continue
                    annual_income = person_income[person["name"]]
                    annual_expense = to_usd(float(person.get("annual_expense_pre_retirement", person.get("annual_expense", 0.0))), person.get("annual_expense_currency", person["base_income_currency"]), rates) * inflation_factor
                    brackets = [
                        {
                            **bracket,
                            "up_to": None if bracket["up_to"] is None else to_usd(float(bracket["up_to"]), bracket["currency"], rates) * inflation_factor,
                        }
                        for bracket in constants.TAX_BRACKETS[person["tax_bracket"]]
                    ]
                    person_tax = progressive_tax(max(0.0, annual_income), brackets)
                    person_contribution = max(0.0, annual_income - annual_expense - person_tax)
                    person_accounts = [item for item in account_state if item["person"] == person["name"]]
                    for item in person_accounts:
                        item["balance"] += person_contribution * float(item.get("contribution_percent", constants.DEFAULT_CONTRIBUTION_PERCENT))
                    contributions += person_contribution
                    taxes += person_tax
            for item in account_state:
                rate = item["return_rate_post_retirement"] if retired_people[item["person"]] else item["return_rate_pre_retirement"]
                item["balance"] *= 1 + rate
            portfolio = sum(item["balance"] for item in account_state)
            if any_retired:
                withdrawal_need = min(income_need, portfolio)
                for person in people:
                    if not retired_people[person["name"]]:
                        continue
                    person_share = person_expense[person["name"]] / income_need if income_need else 0.0
                    person_withdrawal = withdrawal_need * person_share
                    brackets = [
                        {
                            **bracket,
                            "up_to": None if bracket["up_to"] is None else to_usd(float(bracket["up_to"]), bracket["currency"], rates) * inflation_factor,
                        }
                        for bracket in constants.TAX_BRACKETS[person["tax_bracket"]]
                    ]
                    taxes += progressive_tax(person_withdrawal, brackets)
                withdrawal_with_tax = min(portfolio, withdrawal_need + taxes)
                for item in account_state:
                    share = item["balance"] / portfolio if portfolio else 0.0
                    item["balance"] = max(0.0, item["balance"] - withdrawal_with_tax * share)
                portfolio = sum(item["balance"] for item in account_state)
        row = {
            "Year": year,
            "Age": max((int(person["current_age"]) + year_index for person in people), default=0),
            "Phase": "Retirement" if all_retired else "Transition" if any_retired else "Accumulation",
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
                        "Age": row["Age"],
                        "Phase": row["Phase"],
                        "Group": group,
                        "Portfolio": from_usd(balance, display_currency, rates),
                    }
                )
        return pd.DataFrame(grouped_rows)
    return frame


def account_summary(config: dict[str, Any]) -> pd.DataFrame:
    prepare_config(config)
    rates = config["currencies"]
    display_currency = config["display_currency"]
    rows = []
    for person in config["people"]:
        for account in person["accounts"]:
            rows.append(
                {
                    "Person": person["name"],
                    "Account": account["name"],
                    "Balance": from_usd(to_usd(float(account["balance"]), account["currency"], rates), display_currency, rates),
                    "Currency": account["currency"],
                    "Return rate": account.get("return_rate_pre_retirement", account.get("return_rate", constants.DEFAULT_EXPECTED_RETURN)),
                    "Post-retirement return rate": account.get("return_rate_post_retirement", account.get("return_rate_pre_retirement", account.get("return_rate", constants.DEFAULT_EXPECTED_RETURN))),
                }
            )
    return pd.DataFrame(rows)


def year_money_runs_out(projection: pd.DataFrame) -> int | None:
    """Return the year when portfolio first reaches zero or negative, or None if it never happens."""
    for _, row in projection.iterrows():
        if row["Portfolio"] <= 0:
            return int(row["Year"])
    return None


def minimum_safe_retirement_age(config: dict[str, Any], person_index: int) -> int | None:
    """
    Return the lowest retirement age for the given person at which the overall
    portfolio projection does not run out of money before life expectancy.
    Returns None if the portfolio is large enough to survive retirement at the
    person's current age (i.e. there is no lower bound on retirement age).
    """
    prepare_config(config)
    person = config["people"][person_index]
    current_age = int(person.get("current_age", constants.DEFAULT_CURRENT_AGE))
    life_expectancy = int(config["assumptions"].get("life_expectancy", constants.DEFAULT_LIFE_EXPECTANCY))
    if contribution_allocation_errors(config):
        return None
    if life_expectancy <= current_age:
        return None
    # Test immediate retirement first
    immediate_config = deepcopy(config)
    immediate_config["people"][person_index]["retirement_age"] = current_age
    try:
        immediate_projection = project_retirement(immediate_config)
    except (ValueError, KeyError):
        return None
    if year_money_runs_out(immediate_projection) is None:
        return None
    # Search from current_age + 1 to life_expectancy for the lowest safe age
    min_age = max(current_age + 1, constants.UI_MIN_AGE)
    max_age = min(life_expectancy, constants.UI_MAX_AGE)
    if min_age > max_age:
        return None
    for candidate in range(min_age, max_age + 1):
        test_config = deepcopy(config)
        test_config["people"][person_index]["retirement_age"] = candidate
        try:
            projection = project_retirement(test_config)
        except (ValueError, KeyError):
            return None
        if year_money_runs_out(projection) is None:
            return candidate
    return None


def minimum_required_portfolio_size(config: dict[str, Any]) -> float:
    """
    Return the portfolio size at the year when both people have reached their
    minimum safe retirement ages. If either person has no minimum safe age
    (portfolio is already sufficient), return the current portfolio size.
    """
    prepare_config(config)
    people = config["people"]

    # Get minimum safe retirement ages for all people
    safe_ages: list[int] = []
    for i in range(len(people)):
        safe_age = minimum_safe_retirement_age(config, i)
        if safe_age is None:
            # Portfolio is already sufficient for this person
            holdings = account_summary(config)
            return float(holdings["Balance"].sum()) if not holdings.empty else 0.0
        safe_ages.append(safe_age)

    # Build a config where each person retires at their minimum safe age
    test_config = deepcopy(config)
    for i, person in enumerate(test_config["people"]):
        person["retirement_age"] = safe_ages[i]

    # Find the year when the last person reaches their minimum safe age
    current_year = int(test_config["assumptions"]["starting_year"])
    min_current_age = min(int(person["current_age"]) for person in test_config["people"])
    target_year = current_year + max(safe_ages) - min_current_age

    # Run projection with the test config (both at their min safe ages)
    projection = project_retirement(test_config)

    # Find the row for target year
    target_row = projection[projection["Year"] == target_year]
    if target_row.empty:
        # If target year is beyond projection horizon, use the last year
        target_row = projection.iloc[-1:]

    return float(target_row.iloc[0]["Portfolio"])
