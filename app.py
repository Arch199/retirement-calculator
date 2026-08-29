from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pandas as pd
import streamlit as st
from constants import (
    DEFAULT_ACCOUNT_NAME, DEFAULT_BASE_INCOME, DEFAULT_CURRENCIES, DEFAULT_CURRENCY,
    DEFAULT_DIVIDEND_YIELD, DEFAULT_EXPECTED_RETURN, DEFAULT_EXTRA_INCOME,
    DEFAULT_INFLATION_RATE, DEFAULT_PORTFOLIO, DEFAULT_PROJECTION_YEARS,
    DEFAULT_STARTING_YEAR, DEFAULT_TAX_BRACKET, TAX_BRACKETS, UI_EXCHANGE_RATE_STEP,
    UI_MAX_PERCENT, UI_MAX_RATE, UI_MAX_YEAR, UI_MAX_YEARS, UI_MIN_EXCHANGE_RATE,
    UI_MIN_INFLATION, UI_MIN_PERCENT, UI_MIN_RATE, UI_MIN_YEAR, UI_MIN_MONEY,
    UI_MIN_YEARS, UI_PERCENT_STEP,
    UI_MONEY_STEP, UI_PORTFOLIO_STEP,
)


def default_config() -> dict[str, Any]:
    return {
        "assumptions": {
            "current_portfolio": DEFAULT_PORTFOLIO, "current_portfolio_currency": DEFAULT_CURRENCY,
            "base_income": DEFAULT_BASE_INCOME, "base_income_currency": DEFAULT_CURRENCY,
            "static_extra_income": DEFAULT_EXTRA_INCOME, "static_extra_income_currency": DEFAULT_CURRENCY,
            "dividend_yield": DEFAULT_DIVIDEND_YIELD, "inflation_rate": DEFAULT_INFLATION_RATE,
            "expected_return": DEFAULT_EXPECTED_RETURN, "years": DEFAULT_PROJECTION_YEARS,
            "starting_year": DEFAULT_STARTING_YEAR,
        },
        "display_currency": "USD",
        "currencies": deepcopy(DEFAULT_CURRENCIES),
        "people": [
            {
                "name": "Primary",
                "tax_bracket": DEFAULT_TAX_BRACKET,
                "accounts": [
                    {"name": DEFAULT_ACCOUNT_NAME, "balance": DEFAULT_PORTFOLIO, "currency": DEFAULT_CURRENCY, "return": DEFAULT_EXPECTED_RETURN}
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
    for key in ("current_portfolio_currency", "base_income_currency", "static_extra_income_currency"):
        used.add(config["assumptions"].get(key, DEFAULT_CURRENCY))
    for person in config["people"]:
        for account in person["accounts"]:
            used.add(account.get("currency", DEFAULT_CURRENCY))
    return sorted(used)


def prepare_config(config: dict[str, Any]) -> dict[str, Any]:
    """Fill currency defaults so older saved plans remain loadable."""
    config.setdefault("currencies", deepcopy(DEFAULT_CURRENCIES))
    for code, rate in DEFAULT_CURRENCIES.items():
        config["currencies"].setdefault(code, rate)
    config.setdefault("display_currency", "USD")
    assumptions = config["assumptions"]
    for key in ("current_portfolio", "base_income", "static_extra_income"):
        assumptions.setdefault(f"{key}_currency", DEFAULT_CURRENCY)
    for person in config["people"]:
        person.setdefault("tax_bracket", DEFAULT_TAX_BRACKET)
        if person["tax_bracket"] not in TAX_BRACKETS:
            person["tax_bracket"] = DEFAULT_TAX_BRACKET
        for account in person["accounts"]:
            account.setdefault("currency", DEFAULT_CURRENCY)
    return config


def to_usd(value: float, currency: str, rates: dict[str, float]) -> float:
    return value * float(rates.get(currency, 1.0))


def from_usd(value: float, currency: str, rates: dict[str, float]) -> float:
    rate = float(rates.get(currency, 1.0))
    return value / rate if rate else 0.0


def project_retirement(config: dict[str, Any]) -> pd.DataFrame:
    prepare_config(config)
    assumptions = config["assumptions"]
    people = config["people"]
    rates = config["currencies"]
    display_currency = config["display_currency"]
    account_state = [
        {"person": person["name"], "account": account["name"], "balance": to_usd(float(account["balance"]), account["currency"], rates), "return": float(account["return"])}
        for person in people
        for account in person["accounts"]
    ]
    account_total = sum(item["balance"] for item in account_state)
    current_portfolio = to_usd(float(assumptions["current_portfolio"]), assumptions["current_portfolio_currency"], rates)
    if account_total and current_portfolio != account_total:
        scale = current_portfolio / account_total
        for item in account_state:
            item["balance"] *= scale
    rows: list[dict[str, Any]] = []
    portfolio = sum(item["balance"] for item in account_state)

    for year_index in range(int(assumptions["years"]) + 1):
        year = int(assumptions["starting_year"]) + year_index
        inflation_factor = (1 + float(assumptions["inflation_rate"])) ** year_index
        income_need = to_usd(float(assumptions["base_income"]), assumptions["base_income_currency"], rates) * inflation_factor
        income_need += to_usd(float(assumptions["static_extra_income"]), assumptions["static_extra_income_currency"], rates)
        dividend_income = portfolio * float(assumptions["dividend_yield"])
        withdrawal_need = max(0.0, income_need - dividend_income)
        taxes = 0.0
        if year_index > 0:
            for item in account_state:
                item["balance"] *= 1 + item["return"]
            portfolio = sum(item["balance"] for item in account_state)
            withdrawal_need = min(withdrawal_need, portfolio)
            for person in people:
                person_balance = sum(item["balance"] for item in account_state if item["person"] == person["name"])
                person_withdrawal = withdrawal_need * person_balance / portfolio if portfolio else 0.0
                brackets = [{**bracket, "up_to": None if bracket["up_to"] is None else to_usd(float(bracket["up_to"]), bracket["currency"], rates)} for bracket in TAX_BRACKETS[person["tax_bracket"]]]
                taxes += progressive_tax(person_withdrawal, brackets)
            withdrawal_with_tax = min(portfolio, withdrawal_need + taxes)
            for item in account_state:
                share = item["balance"] / portfolio if portfolio else 0.0
                item["balance"] = max(0.0, item["balance"] - withdrawal_with_tax * share)
            portfolio = sum(item["balance"] for item in account_state)
        rows.append(
            {
                "Year": year,
                "Portfolio": from_usd(portfolio, display_currency, rates),
                "Income need": from_usd(income_need, display_currency, rates),
                "Dividend income": from_usd(dividend_income, display_currency, rates),
                "Withdrawal": from_usd(withdrawal_need, display_currency, rates),
                "Estimated tax": from_usd(taxes, display_currency, rates),
                "Net cash need": from_usd(withdrawal_need + taxes, display_currency, rates),
            }
        )

    frame = pd.DataFrame(rows)
    return frame


def account_summary(config: dict[str, Any]) -> pd.DataFrame:
    prepare_config(config)
    rates = config["currencies"]
    display_currency = config["display_currency"]
    rows = []
    for person in config["people"]:
        for account in person["accounts"]:
            rows.append({"Person": person["name"], "Account": account["name"], "Balance": from_usd(to_usd(float(account["balance"]), account["currency"], rates), display_currency, rates), "Currency": account["currency"], "Return": account["return"]})
    return pd.DataFrame(rows)


def money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def render_person_editor(person_index: int, person: dict[str, Any]) -> None:
    currencies = currency_options(st.session_state.config)
    with st.expander(f"{person['name']} · {len(person['accounts'])} account(s)", expanded=person_index == 0):
        person["name"] = st.text_input("Person name", person["name"], key=f"person_name_{person_index}")
        person["tax_bracket"] = st.selectbox("Income tax brackets", list(TAX_BRACKETS), index=list(TAX_BRACKETS).index(person["tax_bracket"]), key=f"tax_bracket_{person_index}")
        st.caption("Tax brackets are maintained in code and selected per person.")

        st.markdown("**Accounts**")
        for account_index, account in enumerate(person["accounts"]):
            columns = st.columns([1.3, 1.1, 0.9, 1, 0.35])
            account["name"] = columns[0].text_input("Account", account["name"], key=f"account_name_{person_index}_{account_index}")
            account["balance"] = columns[1].number_input("Balance", min_value=UI_MIN_MONEY, value=float(account["balance"]), step=UI_MONEY_STEP, key=f"balance_{person_index}_{account_index}")
            account["currency"] = columns[2].selectbox("Currency", currencies, index=currencies.index(account["currency"]), key=f"account_currency_{person_index}_{account_index}")
            account["return"] = columns[3].number_input("Return", min_value=UI_MIN_RATE, max_value=UI_MAX_RATE, value=float(account["return"]), step=UI_PERCENT_STEP, format="%.2f", key=f"return_{person_index}_{account_index}")
            if columns[4].button("×", key=f"remove_account_{person_index}_{account_index}"):
                person["accounts"].pop(account_index)
                st.rerun()
        if st.button("Add account", key=f"add_account_{person_index}"):
            person["accounts"].append({"name": "New account", "balance": UI_MIN_MONEY, "currency": currencies[0], "return": DEFAULT_EXPECTED_RETURN})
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
        for field, label, step in (("current_portfolio", "Current portfolio", UI_PORTFOLIO_STEP), ("base_income", "Base annual income", UI_MONEY_STEP), ("static_extra_income", "Static extra income", UI_MONEY_STEP)):
            input_columns = st.columns([2, 1])
            assumptions[field] = input_columns[0].number_input(label, min_value=UI_MIN_MONEY, value=float(assumptions[field]), step=step)
            currency_key = f"{field}_currency"
            assumptions[currency_key] = input_columns[1].selectbox("Currency", currencies, index=currencies.index(assumptions[currency_key]), key=f"assumption_currency_{field}")
        assumptions["dividend_yield"] = st.number_input("Dividend yield", min_value=UI_MIN_PERCENT, max_value=UI_MAX_PERCENT, value=float(assumptions["dividend_yield"]), step=UI_PERCENT_STEP, format="%.2f")
        assumptions["inflation_rate"] = st.number_input("Inflation rate", min_value=UI_MIN_INFLATION, max_value=UI_MAX_PERCENT, value=float(assumptions["inflation_rate"]), step=UI_PERCENT_STEP, format="%.2f")
        assumptions["expected_return"] = st.number_input("Expected return", min_value=UI_MIN_RATE, max_value=UI_MAX_RATE, value=float(assumptions["expected_return"]), step=UI_PERCENT_STEP, format="%.2f")
        assumptions["years"] = st.slider("Projection years", min_value=UI_MIN_YEARS, max_value=UI_MAX_YEARS, value=int(assumptions["years"]))
        assumptions["starting_year"] = st.number_input("Starting year", min_value=UI_MIN_YEAR, max_value=UI_MAX_YEAR, value=int(assumptions["starting_year"]), step=1)
        config["display_currency"] = st.selectbox("Display currency", currencies, index=currencies.index(config["display_currency"]))
        with st.expander("Exchange rates (1 unit in currency = USD)"):
            for currency in currencies:
                config["currencies"][currency] = st.number_input(currency, min_value=UI_MIN_EXCHANGE_RATE, value=float(config["currencies"].get(currency, 1.0)), step=UI_EXCHANGE_RATE_STEP, format="%.6f", key=f"exchange_rate_{currency}")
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
        config["people"].append({"name": f"Person {len(config['people']) + 1}", "tax_bracket": DEFAULT_TAX_BRACKET, "accounts": []})
        st.rerun()
    if len(config["people"]) > 1 and columns[1].button("Remove last person"):
        config["people"].pop()
        st.rerun()

    projection = project_retirement(config)
    total_balance = account_summary(config)["Balance"].sum()
    ending_balance = float(projection.iloc[-1]["Portfolio"])
    total_accounts = sum(len(person["accounts"]) for person in config["people"])
    metrics = st.columns(4)
    display_currency = config["display_currency"]
    metrics[0].metric("Starting portfolio", money(total_balance, display_currency))
    metrics[1].metric("Projected ending portfolio", money(ending_balance, display_currency), delta=money(ending_balance - total_balance, display_currency))
    metrics[2].metric("People", len(config["people"]))
    metrics[3].metric("Accounts", total_accounts)

    st.subheader("Portfolio projection")
    st.line_chart(projection.set_index("Year")["Portfolio"], y_label="Portfolio value", x_label="Year")
    st.dataframe(projection.style.format({column: "${:,.0f}" for column in projection.columns if column != "Year"}), use_container_width=True, hide_index=True)

    st.subheader("Current holdings")
    holdings = account_summary(config)
    if holdings.empty:
        st.info("Add an account to see holdings rollups.")
    else:
        person_totals = holdings.groupby("Person", as_index=False)["Balance"].sum().rename(columns={"Balance": "Total balance"})
        rollup_columns = st.columns(2)
        with rollup_columns[0]:
            st.markdown("**By person**")
            st.dataframe(person_totals.style.format({"Total balance": "{:,.0f}"}), use_container_width=True, hide_index=True)
        with rollup_columns[1]:
            st.markdown("**By account**")
            st.dataframe(holdings.style.format({"Balance": "{:,.0f}", "Return": "{:.1%}"}), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
