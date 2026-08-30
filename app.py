from __future__ import annotations

import json
from typing import Any, cast

import altair as alt
import streamlit as st

import constants
import calculator

TAX_BRACKETS = constants.TAX_BRACKETS


def money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def format_portfolio_tooltip(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def currency_options(config: dict[str, Any]) -> list[str]:
    used = {config.get("display_currency", constants.DEFAULT_CURRENCY)}
    used.update(config.get("currencies", constants.DEFAULT_CURRENCIES))
    for person in config["people"]:
        for key in ("base_income_currency", "annual_expense_currency"):
            used.add(person.get(key, constants.DEFAULT_CURRENCY))
        for account in person["accounts"]:
            used.add(account.get("currency", constants.DEFAULT_CURRENCY))
    return sorted(used)


def build_portfolio_chart(data: Any, *, currency: str, group_by: bool = False) -> alt.Chart:
    x_field = "Year:O"
    y_field = "Portfolio:Q"
    selection = alt.selection_point(
        nearest=True,
        on="pointerover",
        empty=False,
    )
    tooltip_fields = [
        alt.Tooltip("Year:O", title="Year"),
        alt.Tooltip("Portfolio:Q", title=f"Portfolio ({currency})", format=",.0f"),
    ]
    base = alt.Chart(data).mark_line(point=True).encode(
        x=alt.X(x_field, title="Year"),
        y=alt.Y(y_field, title="Portfolio value", scale=alt.Scale(zero=False), axis=alt.Axis(format=",.0f")),
        tooltip=tooltip_fields,
    )
    if group_by:
        tooltip_fields.insert(1, alt.Tooltip("Group:N", title="Group"))
        base = base.encode(color="Group:N")
    return base.add_params(selection).interactive()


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


def widget_state_keys(config: dict[str, Any]) -> list[str]:
    keys: list[str] = ["inflation_rate", "life_expectancy", "starting_year"]
    keys.extend(f"exchange_rate_{currency}" for currency in config.get("currencies", {}))
    for person_index, person in enumerate(config.get("people", [])):
        keys.extend(
            [
                f"person_name_{person_index}",
                f"current_age_{person_index}",
                f"base_income_{person_index}",
                f"base_income_currency_{person_index}",
                f"income_growth_{person_index}",
                f"annual_expense_{person_index}",
                f"annual_expense_post_retirement_{person_index}",
                f"annual_expense_currency_{person_index}",
                f"retirement_age_{person_index}",
                f"tax_bracket_{person_index}",
            ]
        )
        for account_index, account in enumerate(person.get("accounts", [])):
            keys.extend(
                [
                    f"account_name_{person_index}_{account_index}",
                    f"balance_{person_index}_{account_index}",
                    f"contribution_percent_{person_index}_{account_index}",
                    f"account_currency_{person_index}_{account_index}",
                    f"return_rate_{person_index}_{account_index}",
                    f"return_rate_pre_retirement_{person_index}_{account_index}",
                    f"return_rate_post_retirement_{person_index}_{account_index}",
                ]
            )
    return keys


def sync_session_state_from_config(config: dict[str, Any], state: Any | None = None) -> dict[str, Any]:
    config = calculator.prepare_config(config)
    target = st.session_state if state is None else state
    target = cast(dict[str, Any], target)
    widget_keys = widget_state_keys(config)

    assumptions = config.get("assumptions", {})
    values: dict[str, Any] = {
        "inflation_rate": str(assumptions.get("inflation_rate", 0.0)),
        "life_expectancy": str(assumptions.get("life_expectancy", constants.DEFAULT_LIFE_EXPECTANCY)),
        "starting_year": str(assumptions.get("starting_year", constants.DEFAULT_STARTING_YEAR)),
    }
    for currency, rate in config.get("currencies", {}).items():
        values[f"exchange_rate_{currency}"] = str(rate)

    for person_index, person in enumerate(config.get("people", [])):
        values[f"person_name_{person_index}"] = str(person.get("name", ""))
        values[f"current_age_{person_index}"] = str(person.get("current_age", constants.DEFAULT_CURRENT_AGE))
        values[f"base_income_{person_index}"] = str(person.get("base_income", constants.DEFAULT_BASE_INCOME))
        values[f"base_income_currency_{person_index}"] = person.get("base_income_currency", constants.DEFAULT_CURRENCY)
        values[f"income_growth_{person_index}"] = str(person.get("income_growth", constants.DEFAULT_INCOME_GROWTH))
        values[f"annual_expense_{person_index}"] = str(person.get("annual_expense_pre_retirement", person.get("annual_expense", constants.DEFAULT_ANNUAL_EXPENSE)))
        values[f"annual_expense_post_retirement_{person_index}"] = str(person.get("annual_expense_post_retirement", person.get("annual_expense_pre_retirement", person.get("annual_expense", constants.DEFAULT_ANNUAL_EXPENSE))))
        values[f"annual_expense_currency_{person_index}"] = person.get("annual_expense_currency", person.get("base_income_currency", constants.DEFAULT_CURRENCY))
        values[f"retirement_age_{person_index}"] = str(person.get("retirement_age", constants.DEFAULT_RETIREMENT_AGE))
        values[f"tax_bracket_{person_index}"] = person.get("tax_bracket", constants.DEFAULT_TAX_BRACKET)
        for account_index, account in enumerate(person.get("accounts", [])):
            values[f"account_name_{person_index}_{account_index}"] = str(account.get("name", ""))
            values[f"balance_{person_index}_{account_index}"] = str(account.get("balance", constants.UI_MIN_MONEY))
            values[f"contribution_percent_{person_index}_{account_index}"] = str(account.get("contribution_percent", constants.DEFAULT_CONTRIBUTION_PERCENT))
            values[f"account_currency_{person_index}_{account_index}"] = account.get("currency", constants.DEFAULT_CURRENCY)
            legacy_return_rate = account.get("return_rate", constants.DEFAULT_EXPECTED_RETURN)
            pre_ret = account.get("return_rate_pre_retirement", legacy_return_rate)
            post_ret = account.get("return_rate_post_retirement", pre_ret)
            values[f"return_rate_{person_index}_{account_index}"] = str(legacy_return_rate)
            values[f"return_rate_pre_retirement_{person_index}_{account_index}"] = str(pre_ret)
            values[f"return_rate_post_retirement_{person_index}_{account_index}"] = str(post_ret)

    for key in widget_keys:
        if key not in target:
            target[key] = values.get(key)
    return target


def numeric_input(container: Any, label: str, value: float, *, min_value: float | None = None, max_value: float | None = None, step: float = 1.0, key: str | None = None, help_text: str | None = None) -> float:
    if key is None:
        raw_value = container.text_input(label, value=str(value), help=help_text)
    else:
        raw_value = container.text_input(label, key=key, help=help_text)
    try:
        parsed = sanitize_numeric_input(raw_value)
    except (TypeError, ValueError):
        parsed = float(value)
    if min_value is not None:
        parsed = max(float(min_value), parsed)
    if max_value is not None:
        parsed = min(float(max_value), parsed)
    return parsed


def render_person_editor(person_index: int, person: dict[str, Any], config: dict[str, Any]) -> None:
    currencies = currency_options(config)
    with st.expander(f"{person['name']} · {len(person['accounts'])} account(s)", expanded=person_index == 0):
        person["name"] = st.text_input("Person name", key=f"person_name_{person_index}", help="Display name for this person in the plan.")

        current_age = int(numeric_input(st, "Current age", float(person["current_age"]), min_value=float(constants.UI_MIN_AGE), max_value=float(constants.UI_MAX_AGE), step=1.0, key=f"current_age_{person_index}", help_text="Age today before the projection starts."))
        person["current_age"] = current_age

        life_expectancy = int(config["assumptions"].get("life_expectancy", constants.DEFAULT_LIFE_EXPECTANCY))
        slider_min = max(current_age + 1, constants.UI_MIN_AGE)
        slider_max = min(life_expectancy, constants.UI_MAX_AGE)
        if slider_min > slider_max:
            slider_min = slider_max

        safe_age = calculator.minimum_safe_retirement_age(config, person_index)
        if safe_age is None:
            safe_label = "No minimum (money lasts)"
        else:
            safe_label = f"Min safe: age {safe_age}"

        person["retirement_age"] = int(st.slider(
            f"Retirement age  ({safe_label})",
            min_value=slider_min,
            max_value=slider_max,
            value=int(person["retirement_age"]) if slider_min <= int(person["retirement_age"]) <= slider_max else slider_min,
            key=f"retirement_age_{person_index}",
            help="Age at which this person enters retirement for spending and return assumptions.",
        ))

        income_columns = st.columns([1.3, 0.8, 1.2])
        person["base_income"] = numeric_input(income_columns[0], "Base income", float(person["base_income"]), min_value=float(constants.UI_MIN_MONEY), step=constants.UI_MONEY_STEP, key=f"base_income_{person_index}", help_text="Annual pre-tax income in the selected currency before any growth adjustments.")
        person["base_income_currency"] = income_columns[1].selectbox("Income currency", currencies, key=f"base_income_currency_{person_index}", help="Currency used for the person’s annual income.")
        person["income_growth"] = numeric_input(income_columns[2], "Income growth", float(person.get("income_growth", constants.DEFAULT_INCOME_GROWTH)), min_value=float(constants.UI_MIN_PERCENT), max_value=float(constants.UI_MAX_PERCENT), step=constants.UI_PERCENT_STEP, key=f"income_growth_{person_index}", help_text="Annual percentage growth applied to income before retirement.")

        expense_columns = st.columns([1.2, 1.2, 0.8])
        person["annual_expense_pre_retirement"] = numeric_input(expense_columns[0], "Pre-ret. expense", float(person.get("annual_expense_pre_retirement", person.get("annual_expense", constants.DEFAULT_ANNUAL_EXPENSE))), min_value=float(constants.UI_MIN_MONEY), step=constants.UI_MONEY_STEP, key=f"annual_expense_{person_index}", help_text="Annual spending before retirement in the selected currency.")
        person["annual_expense_post_retirement"] = numeric_input(expense_columns[1], "Post-ret. expense", float(person.get("annual_expense_post_retirement", person.get("annual_expense_pre_retirement", person.get("annual_expense", constants.DEFAULT_ANNUAL_EXPENSE)))), min_value=float(constants.UI_MIN_MONEY), step=constants.UI_MONEY_STEP, key=f"annual_expense_post_retirement_{person_index}", help_text="Annual spending after retirement in the selected currency.")
        person["annual_expense"] = person["annual_expense_pre_retirement"]
        person["annual_expense_currency"] = expense_columns[2].selectbox("Expense cur.", currencies, key=f"annual_expense_currency_{person_index}", help="Currency used for both pre- and post-retirement annual expense amounts.")

        person["tax_bracket"] = st.selectbox("Income tax brackets", list(constants.TAX_BRACKETS), key=f"tax_bracket_{person_index}", help="Tax bracket preset used for the person’s tax calculation.")
        st.caption("Tax brackets are maintained in code and selected per person.")

        st.markdown("**Accounts**")
        for account_index, account in enumerate(person["accounts"]):
            columns = st.columns([1.3, 1.1, 0.9, 0.9, 1.1, 1.1, 0.35])
            account["name"] = columns[0].text_input("Account", key=f"account_name_{person_index}_{account_index}", help="Friendly name for this account.")
            account["balance"] = numeric_input(columns[1], "Balance", float(account["balance"]), min_value=float(constants.UI_MIN_MONEY), step=constants.UI_MONEY_STEP, key=f"balance_{person_index}_{account_index}", help_text="Current balance in the selected currency.")
            account["contribution_percent"] = numeric_input(columns[2], "Cont.", float(account.get("contribution_percent", constants.DEFAULT_CONTRIBUTION_PERCENT)), min_value=float(constants.UI_MIN_PERCENT), max_value=float(constants.UI_MAX_PERCENT), step=constants.UI_PERCENT_STEP, key=f"contribution_percent_{person_index}_{account_index}", help_text="Share of annual new contributions as a decimal, for example 0.25. Each person’s accounts must sum to 1.")
            account["currency"] = columns[3].selectbox("Currency", currencies, key=f"account_currency_{person_index}_{account_index}", help="Currency used for this account’s balance.")
            account["return_rate_pre_retirement"] = numeric_input(columns[4], "Pre-ret.", float(account.get("return_rate_pre_retirement", account.get("return_rate", constants.DEFAULT_EXPECTED_RETURN))), min_value=float(constants.UI_MIN_RATE), max_value=float(constants.UI_MAX_RATE), step=constants.UI_PERCENT_STEP, key=f"return_rate_pre_retirement_{person_index}_{account_index}", help_text="Nominal annual return while the person is still working.")
            account["return_rate_post_retirement"] = numeric_input(columns[5], "Post-ret.", float(account.get("return_rate_post_retirement", account.get("return_rate_pre_retirement", account.get("return_rate", constants.DEFAULT_EXPECTED_RETURN)))), min_value=float(constants.UI_MIN_RATE), max_value=float(constants.UI_MAX_RATE), step=constants.UI_PERCENT_STEP, key=f"return_rate_post_retirement_{person_index}_{account_index}", help_text="Nominal annual return after retirement begins.")
            account["return_rate"] = account["return_rate_pre_retirement"]
            if columns[6].button("×", key=f"remove_account_{person_index}_{account_index}", help="Remove this account from the plan."):
                person["accounts"].pop(account_index)
                st.rerun()
        error = calculator.person_contribution_allocation_error(person)
        if error:
            st.error(error)
        if st.button("Add account", key=f"add_account_{person_index}", help="Create another account for this person."):
            person["accounts"].append({"name": "New account", "balance": constants.UI_MIN_MONEY, "currency": currencies[0], "return_rate": constants.DEFAULT_EXPECTED_RETURN, "return_rate_pre_retirement": constants.DEFAULT_EXPECTED_RETURN, "return_rate_post_retirement": constants.DEFAULT_EXPECTED_RETURN, "contribution_percent": constants.DEFAULT_CONTRIBUTION_PERCENT})
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="Retirement Calculator", page_icon="📈", layout="wide")
    st.title("Retirement Calculator")
    st.caption("A configurable long-range view of income, taxes, and portfolio durability.")
    if "config" not in st.session_state:
        st.session_state.config = constants.default_config()
    config = calculator.prepare_config(st.session_state.config)
    sync_session_state_from_config(config, st.session_state)
    assumptions = config["assumptions"]
    currencies = currency_options(config)

    with st.sidebar:
        st.header("Plan assumptions")
        assumptions["inflation_rate"] = numeric_input(st.sidebar, "Inflation rate", float(assumptions["inflation_rate"]), min_value=float(constants.UI_MIN_INFLATION), max_value=float(constants.UI_MAX_PERCENT), step=constants.UI_PERCENT_STEP, key="inflation_rate")
        min_age = min((int(person.get("current_age", constants.DEFAULT_CURRENT_AGE)) for person in config["people"]), default=constants.DEFAULT_CURRENT_AGE)
        assumptions["life_expectancy"] = int(numeric_input(st.sidebar, "Life expectancy", float(assumptions.get("life_expectancy", constants.DEFAULT_LIFE_EXPECTANCY)), min_value=float(max(min_age, constants.UI_MIN_AGE)), max_value=float(constants.UI_MAX_AGE), step=1.0, key="life_expectancy"))
        assumptions["years"] = max(0, assumptions["life_expectancy"] - min_age)
        assumptions["starting_year"] = int(numeric_input(st.sidebar, "Starting year", float(assumptions["starting_year"]), min_value=float(constants.UI_MIN_YEAR), max_value=float(constants.UI_MAX_YEAR), step=1.0, key="starting_year"))
        config["display_currency"] = st.selectbox("Display currency", currencies, index=currencies.index(config["display_currency"]))
        with st.expander("Exchange rates (1 unit in currency = USD)"):
            for currency in currencies:
                config["currencies"][currency] = numeric_input(st, currency, float(config["currencies"].get(currency, 1.0)), min_value=float(constants.UI_MIN_EXCHANGE_RATE), step=constants.UI_EXCHANGE_RATE_STEP, key=f"exchange_rate_{currency}")
        st.divider()
        st.header("Plan files")
        uploaded = st.file_uploader("Load JSON plan", type="json")
        if uploaded is not None and st.button("Load uploaded plan"):
            loaded_config = calculator.prepare_config(json.load(uploaded))
            for key in widget_state_keys(loaded_config):
                st.session_state.pop(key, None)
            st.session_state.config = loaded_config
            st.rerun()
        st.download_button("Save plan as JSON", data=json.dumps(config, indent=2), file_name="retirement-plan.json", mime="application/json")

    st.subheader("People and accounts")
    for person_index, person in enumerate(config["people"]):
        render_person_editor(person_index, person, config)
    columns = st.columns([1, 1, 4])
    if columns[0].button("Add person"):
        config["people"].append({"name": f"Person {len(config['people']) + 1}", "current_age": constants.DEFAULT_CURRENT_AGE, "base_income": constants.DEFAULT_BASE_INCOME, "base_income_currency": constants.DEFAULT_CURRENCY, "annual_expense": constants.DEFAULT_ANNUAL_EXPENSE, "annual_expense_currency": constants.DEFAULT_CURRENCY, "income_growth": constants.DEFAULT_INCOME_GROWTH, "retirement_age": constants.DEFAULT_RETIREMENT_AGE, "tax_bracket": constants.DEFAULT_TAX_BRACKET, "accounts": []})
        st.rerun()
    if len(config["people"]) > 1 and columns[1].button("Remove last person"):
        config["people"].pop()
        st.rerun()

    allocation_errors = calculator.contribution_allocation_errors(config)
    holdings = calculator.account_summary(config)
    total_balance = float(holdings["Balance"].sum()) if not holdings.empty else 0.0
    total_accounts = sum(len(person["accounts"]) for person in config["people"])
    display_currency = config["display_currency"]
    overall_projection = None
    projection = None
    projection_view = "Overall"
    if not allocation_errors:
        projection_view = st.selectbox("Projection grouping", ["Overall", "Person", "Account"])
        overall_projection = calculator.project_retirement(config)
        projection = overall_projection if projection_view == "Overall" else calculator.project_retirement(config, group_by=projection_view)

    metrics = st.columns(4)
    metrics[0].metric("Starting portfolio", money(total_balance, display_currency))
    if overall_projection is not None:
        ending_balance = float(overall_projection.iloc[-1]["Portfolio"])
        running_out_year = calculator.year_money_runs_out(overall_projection)
        if running_out_year is not None:
            metrics[1].metric("Projected ending portfolio", f"Runs out {running_out_year}")
        else:
            metrics[1].metric("Projected ending portfolio", money(ending_balance, display_currency), delta=money(ending_balance - total_balance, display_currency))
    else:
        metrics[1].metric("Projected ending portfolio", "—")
    min_required = calculator.minimum_required_portfolio_size(config)
    metrics[2].metric("Minimum required", money(min_required, display_currency))

    st.subheader("Portfolio projection")
    if allocation_errors:
        for message in allocation_errors:
            st.error(message)
    elif projection is not None:
        if projection_view == "Overall":
            chart = build_portfolio_chart(projection[["Year", "Portfolio"]].copy(), currency=display_currency)
        else:
            chart = build_portfolio_chart(projection[["Year", "Group", "Portfolio"]].copy(), currency=display_currency, group_by=True)
        st.altair_chart(chart, width='stretch')
        currency_columns = projection.select_dtypes(include="number").columns.difference(["Year", "Age"])
        st.dataframe(projection.style.format({column: "${:,.0f}" for column in currency_columns}), width="stretch", hide_index=True)

    st.subheader("Current holdings")
    if holdings.empty:
        st.info("Add an account to see holdings rollups.")
    else:
        holdings_grouping = st.selectbox("Holdings grouping", ["Person", "Account"])
        if holdings_grouping == "Person":
            display_holdings = holdings.groupby("Person", as_index=False)[["Balance"]].sum().rename(columns={"Balance": "Total balance"})
            st.dataframe(display_holdings.style.format({"Total balance": "{:,.0f}"}), width="stretch", hide_index=True)
        else:
            st.dataframe(holdings.style.format({"Balance": "{:,.0f}", "Return rate": "{:.1%}", "Post-retirement return rate": "{:.1%}"}), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
