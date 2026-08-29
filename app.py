from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pandas as pd
import streamlit as st
from constants import (
    DEFAULT_ACCOUNT_NAME, DEFAULT_ANNUAL_EXPENSE, DEFAULT_BASE_INCOME, DEFAULT_CURRENCIES,
    DEFAULT_CURRENCY, DEFAULT_EXPECTED_RETURN, DEFAULT_CURRENT_AGE, DEFAULT_INCOME_GROWTH,
    DEFAULT_INFLATION_RATE, DEFAULT_PORTFOLIO, DEFAULT_PROJECTION_YEARS,
    DEFAULT_RETIREMENT_AGE, DEFAULT_STARTING_YEAR, DEFAULT_TAX_BRACKET, TAX_BRACKETS,
    UI_EXCHANGE_RATE_STEP, UI_MAX_AGE, UI_MAX_PERCENT, UI_MAX_RATE, UI_MAX_YEAR,
    UI_MAX_YEARS, UI_MIN_EXCHANGE_RATE, UI_MIN_AGE, UI_MIN_INFLATION, UI_MIN_PERCENT,
    UI_MIN_RATE, UI_MIN_YEAR, UI_MIN_MONEY, UI_MIN_YEARS, UI_PERCENT_STEP, UI_MONEY_STEP,
)


def default_config() -> dict[str, Any]:
    return {
        "assumptions": {
            "inflation_rate": DEFAULT_INFLATION_RATE, "years": DEFAULT_PROJECTION_YEARS,
            "starting_year": DEFAULT_STARTING_YEAR,
        },
        "display_currency": DEFAULT_CURRENCY,
        "currencies": deepcopy(DEFAULT_CURRENCIES),
        "people": [
            {
                "name": "Primary",
                "current_age": DEFAULT_CURRENT_AGE,
                "base_income": DEFAULT_BASE_INCOME, "base_income_currency": DEFAULT_CURRENCY,
                "annual_expense": DEFAULT_ANNUAL_EXPENSE, "annual_expense_currency": DEFAULT_CURRENCY,
                "income_growth": DEFAULT_INCOME_GROWTH,
                "retirement_age": DEFAULT_RETIREMENT_AGE,
                "tax_bracket": DEFAULT_TAX_BRACKET,
                "accounts": [
                    {"name": DEFAULT_ACCOUNT_NAME, "balance": DEFAULT_PORTFOLIO, "currency": DEFAULT_CURRENCY, "return_rate": DEFAULT_EXPECTED_RETURN}
                ],
            }
        ],
    }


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


def currency_options(config: dict[str, Any]) -> list[str]:
    used = {config.get("display_currency", DEFAULT_CURRENCY)}
    used.update(config.get("currencies", DEFAULT_CURRENCIES))
    for person in config["people"]:
        for key in ("base_income_currency", "annual_expense_currency"):
            used.add(person.get(key, DEFAULT_CURRENCY))
        for account in person["accounts"]:
            used.add(account.get("currency", DEFAULT_CURRENCY))
    return sorted(used)


def prepare_config(config: dict[str, Any]) -> dict[str, Any]:
    """Fill currency defaults so older saved plans remain loadable."""
    config.setdefault("currencies", deepcopy(DEFAULT_CURRENCIES))
    for code, rate in DEFAULT_CURRENCIES.items():
        config["currencies"].setdefault(code, rate)
    config.setdefault("display_currency", DEFAULT_CURRENCY)
    assumptions = config["assumptions"]
    legacy_current_age = assumptions.get("current_age", DEFAULT_CURRENT_AGE)
    legacy_retirement_age = assumptions.get("retirement_age", DEFAULT_RETIREMENT_AGE)
    legacy_base = assumptions.get("base_income", DEFAULT_BASE_INCOME)
    legacy_base_currency = assumptions.get("base_income_currency", DEFAULT_CURRENCY)
    legacy_expense = assumptions.get("annual_expense", DEFAULT_ANNUAL_EXPENSE)
    legacy_expense_currency = assumptions.get("annual_expense_currency", DEFAULT_CURRENCY)
    for person_index, person in enumerate(config["people"]):
        person.setdefault("current_age", legacy_current_age)
        if "base_income" not in person:
            person["base_income"] = legacy_base if person_index == 0 else DEFAULT_BASE_INCOME
        person.setdefault("base_income_currency", legacy_base_currency)
        person.setdefault("annual_expense", legacy_expense)
        person.setdefault("annual_expense_currency", legacy_expense_currency)
        person.setdefault("income_growth", DEFAULT_INCOME_GROWTH)
        person.setdefault("retirement_age", legacy_retirement_age)
        person.setdefault("tax_bracket", DEFAULT_TAX_BRACKET)
        if person["tax_bracket"] not in TAX_BRACKETS:
            person["tax_bracket"] = DEFAULT_TAX_BRACKET
        for account in person["accounts"]:
            account.setdefault("currency", DEFAULT_CURRENCY)
            account.setdefault("return_rate", account.get("return", DEFAULT_EXPECTED_RETURN))
    return config


def to_usd(value: float, currency: str, rates: dict[str, float]) -> float:
    return value * float(rates.get(currency, 1.0))


def from_usd(value: float, currency: str, rates: dict[str, float]) -> float:
    rate = float(rates.get(currency, 1.0))
    return value / rate if rate else 0.0


def project_retirement(config: dict[str, Any], group_by: str | None = None) -> pd.DataFrame:
    prepare_config(config)
    assumptions = config["assumptions"]
    people = config["people"]
    rates = config["currencies"]
    display_currency = config["display_currency"]
    account_state = [
        {"person": person["name"], "account": account["name"], "balance": to_usd(float(account["balance"]), account["currency"], rates), "return_rate": float(account["return_rate"])}
        for person in people
        for account in person["accounts"]
    ]
    rows: list[dict[str, Any]] = []
    portfolio = sum(item["balance"] for item in account_state)

    for year_index in range(int(assumptions["years"]) + 1):
        year = int(assumptions["starting_year"]) + year_index
        inflation_factor = (1 + float(assumptions["inflation_rate"])) ** year_index
        retired_people = {person["name"]: int(person["current_age"]) + year_index >= int(person["retirement_age"]) for person in people}
        all_retired = all(retired_people.values()) if people else False
        any_retired = any(retired_people.values())
        contributions = 0.0
        person_income = {
            person["name"]: to_usd(float(person["base_income"]), person["base_income_currency"], rates)
            * ((1 + float(person.get("income_growth", 0.0))) ** year_index)
            for person in people
        }
        person_expense = {
            person["name"]: to_usd(float(person.get("annual_expense", 0.0)), person.get("annual_expense_currency", person["base_income_currency"]), rates) * inflation_factor
            for person in people
        }
        income_need = sum(person_expense[name] for name, retired in retired_people.items() if retired)
        withdrawal_need = income_need
        taxes = 0.0
        if year_index > 0:
            if not all_retired:
                for person in people:
                    if retired_people[person["name"]]:
                        continue
                    annual_income = person_income[person["name"]]
                    annual_expense = person_expense[person["name"]]
                    brackets = [{**bracket, "up_to": None if bracket["up_to"] is None else to_usd(float(bracket["up_to"]), bracket["currency"], rates) * inflation_factor} for bracket in TAX_BRACKETS[person["tax_bracket"]]]
                    person_tax = progressive_tax(max(0.0, annual_income - annual_expense), brackets)
                    person_contribution = max(0.0, annual_income - annual_expense - person_tax)
                    person_accounts = [item for item in account_state if item["person"] == person["name"]]
                    account_total = sum(item["balance"] for item in person_accounts)
                    for item in person_accounts:
                        share = item["balance"] / account_total if account_total else 1 / len(person_accounts) if person_accounts else 0.0
                        item["balance"] += person_contribution * share
                    contributions += person_contribution
            for item in account_state:
                item["balance"] *= 1 + item["return_rate"]
            portfolio = sum(item["balance"] for item in account_state)
            if any_retired:
                withdrawal_need = min(withdrawal_need, portfolio)
                for person in people:
                    if not retired_people[person["name"]]:
                        continue
                    person_withdrawal = withdrawal_need * person_expense[person["name"]] / income_need if income_need else 0.0
                    brackets = [{**bracket, "up_to": None if bracket["up_to"] is None else to_usd(float(bracket["up_to"]), bracket["currency"], rates) * inflation_factor} for bracket in TAX_BRACKETS[person["tax_bracket"]]]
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
                grouped_rows.append({"Year": row["Year"], "Age": row["Age"], "Phase": row["Phase"], "Group": group, "Portfolio": from_usd(balance, display_currency, rates)})
        return pd.DataFrame(grouped_rows)
    return frame


def account_summary(config: dict[str, Any]) -> pd.DataFrame:
    prepare_config(config)
    rates = config["currencies"]
    display_currency = config["display_currency"]
    rows = []
    for person in config["people"]:
        for account in person["accounts"]:
            rows.append({"Person": person["name"], "Account": account["name"], "Balance": from_usd(to_usd(float(account["balance"]), account["currency"], rates), display_currency, rates), "Currency": account["currency"], "Return rate": account["return_rate"]})
    return pd.DataFrame(rows)


def money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def sanitize_numeric_input(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = "".join(str(value).strip().split()).replace(",", "")
    if cleaned in {"", "+", "-", ".", "+.", "-."}:
        raise ValueError("Empty numeric input")
    return float(cleaned)


def numeric_input(container: Any, label: str, value: float, *, min_value: float | None = None, max_value: float | None = None, step: float = 1.0, key: str | None = None) -> float:
    raw_value = container.text_input(label, value=str(value), key=key)
    try:
        parsed = sanitize_numeric_input(raw_value)
    except (TypeError, ValueError):
        parsed = float(value)
    if min_value is not None:
        parsed = max(float(min_value), parsed)
    if max_value is not None:
        parsed = min(float(max_value), parsed)
    return parsed


def render_person_editor(person_index: int, person: dict[str, Any]) -> None:
    currencies = currency_options(st.session_state.config)
    with st.expander(f"{person['name']} · {len(person['accounts'])} account(s)", expanded=person_index == 0):
        person["name"] = st.text_input("Person name", person["name"], key=f"person_name_{person_index}")
        person["current_age"] = int(numeric_input(st, "Current age", float(person["current_age"]), min_value=float(UI_MIN_AGE), max_value=float(UI_MAX_AGE), step=1.0, key=f"current_age_{person_index}"))
        income_columns = st.columns([1.3, 0.9, 1.2, 1.3, 0.9])
        person["base_income"] = numeric_input(income_columns[0], "Base income", float(person["base_income"]), min_value=float(UI_MIN_MONEY), step=UI_MONEY_STEP, key=f"base_income_{person_index}")
        person["base_income_currency"] = income_columns[1].selectbox("Currency", currencies, index=currencies.index(person["base_income_currency"]), key=f"base_income_currency_{person_index}")
        person["income_growth"] = numeric_input(income_columns[2], "Income growth", float(person.get("income_growth", DEFAULT_INCOME_GROWTH)), min_value=float(UI_MIN_PERCENT), max_value=float(UI_MAX_PERCENT), step=UI_PERCENT_STEP, key=f"income_growth_{person_index}")
        person["annual_expense"] = numeric_input(income_columns[3], "Annual expense", float(person.get("annual_expense", DEFAULT_ANNUAL_EXPENSE)), min_value=float(UI_MIN_MONEY), step=UI_MONEY_STEP, key=f"annual_expense_{person_index}")
        person["annual_expense_currency"] = income_columns[4].selectbox("Expense cur.", currencies, index=currencies.index(person.get("annual_expense_currency", person["base_income_currency"])), key=f"annual_expense_currency_{person_index}")
        person["retirement_age"] = int(numeric_input(st, "Retirement age", float(person["retirement_age"]), min_value=float(UI_MIN_AGE), max_value=float(UI_MAX_AGE), step=1.0, key=f"retirement_age_{person_index}"))
        person["tax_bracket"] = st.selectbox("Income tax brackets", list(TAX_BRACKETS), index=list(TAX_BRACKETS).index(person["tax_bracket"]), key=f"tax_bracket_{person_index}")
        st.caption("Tax brackets are maintained in code and selected per person.")

        st.markdown("**Accounts**")
        for account_index, account in enumerate(person["accounts"]):
            columns = st.columns([1.3, 1.1, 0.9, 1, 0.35])
            account["name"] = columns[0].text_input("Account", account["name"], key=f"account_name_{person_index}_{account_index}")
            account["balance"] = numeric_input(columns[1], "Balance", float(account["balance"]), min_value=float(UI_MIN_MONEY), step=UI_MONEY_STEP, key=f"balance_{person_index}_{account_index}")
            account["currency"] = columns[2].selectbox("Currency", currencies, index=currencies.index(account["currency"]), key=f"account_currency_{person_index}_{account_index}")
            account["return_rate"] = numeric_input(columns[3], "Return rate", float(account["return_rate"]), min_value=float(UI_MIN_RATE), max_value=float(UI_MAX_RATE), step=UI_PERCENT_STEP, key=f"return_rate_{person_index}_{account_index}")
            if columns[4].button("×", key=f"remove_account_{person_index}_{account_index}"):
                person["accounts"].pop(account_index)
                st.rerun()
        if st.button("Add account", key=f"add_account_{person_index}"):
            person["accounts"].append({"name": "New account", "balance": UI_MIN_MONEY, "currency": currencies[0], "return_rate": DEFAULT_EXPECTED_RETURN})
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="Retirement Calculator", page_icon="📈", layout="wide")
    st.title("Retirement Calculator")
    st.caption("A configurable long-range view of income, taxes, and portfolio durability.")
    if "config" not in st.session_state:
        st.session_state.config = default_config()
    config = prepare_config(st.session_state.config)
    assumptions = config["assumptions"]
    currencies = currency_options(config)

    with st.sidebar:
        st.header("Plan assumptions")
        assumptions["inflation_rate"] = numeric_input(st.sidebar, "Inflation rate", float(assumptions["inflation_rate"]), min_value=float(UI_MIN_INFLATION), max_value=float(UI_MAX_PERCENT), step=UI_PERCENT_STEP, key="inflation_rate")
        assumptions["years"] = int(st.slider("Projection years", min_value=UI_MIN_YEARS, max_value=UI_MAX_YEARS, value=int(assumptions["years"])))
        assumptions["starting_year"] = int(numeric_input(st.sidebar, "Starting year", float(assumptions["starting_year"]), min_value=float(UI_MIN_YEAR), max_value=float(UI_MAX_YEAR), step=1.0, key="starting_year"))
        config["display_currency"] = st.selectbox("Display currency", currencies, index=currencies.index(config["display_currency"]))
        with st.expander("Exchange rates (1 unit in currency = USD)"):
            for currency in currencies:
                config["currencies"][currency] = numeric_input(st, currency, float(config["currencies"].get(currency, 1.0)), min_value=float(UI_MIN_EXCHANGE_RATE), step=UI_EXCHANGE_RATE_STEP, key=f"exchange_rate_{currency}")
        st.divider()
        st.header("Plan files")
        uploaded = st.file_uploader("Load JSON plan", type="json")
        if uploaded is not None and st.button("Load uploaded plan"):
            st.session_state.config = json.load(uploaded)
            st.rerun()
        st.download_button("Save plan as JSON", data=json.dumps(config, indent=2), file_name="retirement-plan.json", mime="application/json")

    st.subheader("People and accounts")
    for person_index, person in enumerate(config["people"]):
        render_person_editor(person_index, person)
    columns = st.columns([1, 1, 4])
    if columns[0].button("Add person"):
        config["people"].append({"name": f"Person {len(config['people']) + 1}", "current_age": DEFAULT_CURRENT_AGE, "base_income": DEFAULT_BASE_INCOME, "base_income_currency": DEFAULT_CURRENCY, "annual_expense": DEFAULT_ANNUAL_EXPENSE, "annual_expense_currency": DEFAULT_CURRENCY, "income_growth": DEFAULT_INCOME_GROWTH, "retirement_age": DEFAULT_RETIREMENT_AGE, "tax_bracket": DEFAULT_TAX_BRACKET, "accounts": []})
        st.rerun()
    if len(config["people"]) > 1 and columns[1].button("Remove last person"):
        config["people"].pop()
        st.rerun()

    projection_view = st.selectbox("Projection grouping", ["Overall", "Person", "Account"])
    overall_projection = project_retirement(config)
    projection = overall_projection if projection_view == "Overall" else project_retirement(config, group_by=projection_view)
    total_balance = account_summary(config)["Balance"].sum()
    ending_balance = float(overall_projection.iloc[-1]["Portfolio"])
    total_accounts = sum(len(person["accounts"]) for person in config["people"])
    metrics = st.columns(4)
    display_currency = config["display_currency"]
    metrics[0].metric("Starting portfolio", money(total_balance, display_currency))
    metrics[1].metric("Projected ending portfolio", money(ending_balance, display_currency), delta=money(ending_balance - total_balance, display_currency))
    metrics[2].metric("People", len(config["people"]))
    metrics[3].metric("Accounts", total_accounts)

    st.subheader("Portfolio projection")
    if projection_view == "Overall":
        st.line_chart(projection.set_index("Year")["Portfolio"], y_label="Portfolio value", x_label="Year")
    else:
        st.line_chart(projection.pivot(index="Year", columns="Group", values="Portfolio"), y_label="Portfolio value", x_label="Year")
    currency_columns = projection.select_dtypes(include="number").columns.difference(["Year", "Age"])
    st.dataframe(projection.style.format({column: "${:,.0f}" for column in currency_columns}), use_container_width=True, hide_index=True)

    st.subheader("Current holdings")
    holdings = account_summary(config)
    if holdings.empty:
        st.info("Add an account to see holdings rollups.")
    else:
        holdings_grouping = st.selectbox("Holdings grouping", ["Person", "Account"])
        if holdings_grouping == "Person":
            display_holdings = holdings.groupby("Person", as_index=False)["Balance"].sum().rename(columns={"Balance": "Total balance"})
            st.dataframe(display_holdings.style.format({"Total balance": "{:,.0f}"}), use_container_width=True, hide_index=True)
        else:
            st.dataframe(holdings.style.format({"Balance": "{:,.0f}", "Return rate": "{:.1%}"}), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
