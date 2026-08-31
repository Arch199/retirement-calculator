from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import altair as alt
import streamlit as st

import constants
from constants import Assumptions, Config, Account, Person
import calculator

TAX_BRACKETS = constants.TAX_BRACKETS

__all__ = [
    "money",
    "format_portfolio_tooltip",
    "currency_options",
    "build_portfolio_chart",
    "sanitize_numeric_input",
    "widget_state_keys",
    "sync_session_state_from_config",
    "numeric_input",
    "render_person_editor",
    "main",
]


def money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def format_portfolio_tooltip(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def currency_options(config: Config) -> list[str]:
    used = {config.display_currency}
    used.update(config.currencies)
    for person in config.people:
        used.add(person.base_income_currency)
        used.add(person.annual_expense_currency)
        for account in person.accounts:
            used.add(account.currency)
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


def widget_state_keys(config: Config) -> list[str]:
    assumptions = config.assumptions
    keys: list[str] = ["inflation_rate", "start_year", "retirement_year", "end_year"]
    keys.extend(f"exchange_rate_{currency}" for currency in config.currencies)
    for person_index, person in enumerate(config.people):
        keys.extend(
            [
                f"person_name_{person_index}",
                f"base_income_{person_index}",
                f"base_income_currency_{person_index}",
                f"income_growth_{person_index}",
                f"annual_expense_{person_index}",
                f"annual_expense_post_retirement_{person_index}",
                f"annual_expense_currency_{person_index}",
                f"tax_bracket_{person_index}",
            ]
        )
        for account_index, account in enumerate(person.accounts):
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


def sync_session_state_from_config(config: Config, state: Any | None = None) -> Any:
    target: Any = st.session_state if state is None else state
    widget_keys = widget_state_keys(config)

    assumptions = config.assumptions
    values: dict[str, Any] = {
        "inflation_rate": str(assumptions.inflation_rate),
        "start_year": str(assumptions.start_year),
        "retirement_year": str(assumptions.retirement_year),
        "end_year": str(assumptions.end_year),
    }
    for currency, rate in config.currencies.items():
        values[f"exchange_rate_{currency}"] = str(rate)

    for person_index, person in enumerate(config.people):
        values[f"person_name_{person_index}"] = str(person.name)
        values[f"base_income_{person_index}"] = str(person.base_income)
        values[f"base_income_currency_{person_index}"] = person.base_income_currency
        values[f"income_growth_{person_index}"] = str(person.income_growth)
        values[f"annual_expense_{person_index}"] = str(person.annual_expense_pre_retirement)
        values[f"annual_expense_post_retirement_{person_index}"] = str(person.annual_expense_post_retirement)
        values[f"annual_expense_currency_{person_index}"] = person.annual_expense_currency
        values[f"tax_bracket_{person_index}"] = person.tax_bracket
        for account_index, account in enumerate(person.accounts):
            values[f"account_name_{person_index}_{account_index}"] = str(account.name)
            values[f"balance_{person_index}_{account_index}"] = str(account.balance)
            values[f"contribution_percent_{person_index}_{account_index}"] = str(account.contribution_percent)
            values[f"account_currency_{person_index}_{account_index}"] = account.currency
            values[f"return_rate_{person_index}_{account_index}"] = str(account.return_rate_pre_retirement)
            values[f"return_rate_pre_retirement_{person_index}_{account_index}"] = str(account.return_rate_pre_retirement)
            values[f"return_rate_post_retirement_{person_index}_{account_index}"] = str(account.return_rate_post_retirement)

    for key in widget_keys:
        if key not in target:
            target[key] = values.get(key)
    return target


def _read_float(state: Any, key: str, default: float) -> float:
    """Read a float from session_state, falling back to default for empty/invalid values."""
    raw = state.get(key)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _read_int(state: Any, key: str, default: int) -> int:
    """Read an int from session_state, falling back to default for empty/invalid values."""
    raw = state.get(key)
    if raw is None or raw == "":
        return default
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return default


def config_from_session_state(state: Any) -> Config:
    """Rebuild Config from flattened session_state widget keys.

    Empty or invalid string values (which text_input widgets can produce when the
    user clears a field) fall back to the defaults from constants.py.
    """
    assumptions = Assumptions(
        inflation_rate=_read_float(state, "inflation_rate", constants.DEFAULT_INFLATION_RATE),
        start_year=_read_int(state, "start_year", constants.DEFAULT_START_YEAR),
        retirement_year=_read_int(state, "retirement_year", constants.DEFAULT_RETIREMENT_YEAR),
        end_year=_read_int(state, "end_year", constants.DEFAULT_END_YEAR),
    )
    currencies: dict[str, float] = {}
    for currency in state.get("currencies", []):
        currencies[currency] = _read_float(state, f"exchange_rate_{currency}", 1.0)
    display_currency = str(state.get("display_currency", constants.DEFAULT_CURRENCY))
    people: list[Person] = []
    person_index = 0
    while True:
        name_key = f"person_name_{person_index}"
        if name_key not in state:
            break
        accounts: list[Account] = []
        account_index = 0
        while True:
            bal_key = f"balance_{person_index}_{account_index}"
            if bal_key not in state:
                break
            accounts.append(Account(
                name=str(state.get(f"account_name_{person_index}_{account_index}", "Account")),
                balance=_read_float(state, bal_key, 0.0),
                currency=str(state.get(f"account_currency_{person_index}_{account_index}", "USD")),
                return_rate_pre_retirement=_read_float(state, f"return_rate_pre_retirement_{person_index}_{account_index}", 0.0),
                return_rate_post_retirement=_read_float(state, f"return_rate_post_retirement_{person_index}_{account_index}", 0.0),
                contribution_percent=_read_float(state, f"contribution_percent_{person_index}_{account_index}", 1.0),
            ))
            account_index += 1
        people.append(Person(
            name=str(state.get(name_key, f"Person {person_index + 1}")),
            base_income=_read_float(state, f"base_income_{person_index}", 0.0),
            base_income_currency=str(state.get(f"base_income_currency_{person_index}", "USD")),
            annual_expense_pre_retirement=_read_float(state, f"annual_expense_{person_index}", 0.0),
            annual_expense_post_retirement=_read_float(state, f"annual_expense_post_retirement_{person_index}", 0.0),
            annual_expense_currency=str(state.get(f"annual_expense_currency_{person_index}", "USD")),
            income_growth=_read_float(state, f"income_growth_{person_index}", 0.0),
            tax_bracket=str(state.get(f"tax_bracket_{person_index}", constants.DEFAULT_TAX_BRACKET)),
            accounts=accounts,
        ))
        person_index += 1
    return Config(
        assumptions=assumptions,
        display_currency=display_currency,
        currencies=currencies,
        people=people,
    )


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


def render_person_editor(person_index: int, person: Person, config: Config) -> None:
    currencies = currency_options(config)
    with st.expander(f"{person.name} · {len(person.accounts)} account(s)", expanded=person_index == 0):
        st.text_input("Person name", key=f"person_name_{person_index}", help="Display name for this person in the plan.")

        income_columns = st.columns([1.3, 0.8, 1.2])
        numeric_input(income_columns[0], "Base income", person.base_income, min_value=float(constants.UI_MIN_MONEY), step=constants.UI_MONEY_STEP, key=f"base_income_{person_index}", help_text="Annual pre-tax income in the selected currency before any growth adjustments.")
        income_columns[1].selectbox("Income currency", currencies, key=f"base_income_currency_{person_index}", help="Currency used for the person's annual income.")
        numeric_input(income_columns[2], "Income growth", person.income_growth, min_value=float(constants.UI_MIN_PERCENT), max_value=float(constants.UI_MAX_PERCENT), step=constants.UI_PERCENT_STEP, key=f"income_growth_{person_index}", help_text="Annual percentage growth applied to income before retirement.")

        expense_columns = st.columns([1.2, 1.2, 0.8])
        numeric_input(expense_columns[0], "Pre-ret. expense", person.annual_expense_pre_retirement, min_value=float(constants.UI_MIN_MONEY), step=constants.UI_MONEY_STEP, key=f"annual_expense_{person_index}", help_text="Annual spending before retirement in the selected currency.")
        numeric_input(expense_columns[1], "Post-ret. expense", person.annual_expense_post_retirement, min_value=float(constants.UI_MIN_MONEY), step=constants.UI_MONEY_STEP, key=f"annual_expense_post_retirement_{person_index}", help_text="Annual spending after retirement in the selected currency.")
        expense_columns[2].selectbox("Expense cur.", currencies, key=f"annual_expense_currency_{person_index}", help="Currency used for both pre- and post-retirement annual expense amounts.")

        st.selectbox("Income tax brackets", list(constants.TAX_BRACKETS), key=f"tax_bracket_{person_index}", help="Tax bracket preset used for the person's tax calculation.")
        st.caption("Tax brackets are maintained in code and selected per person.")

        st.markdown("**Accounts**")
        for account_index, account in enumerate(person.accounts):
            columns = st.columns([1.3, 1.1, 0.9, 0.9, 1.1, 1.1, 0.35])
            st.text_input("Account", key=f"account_name_{person_index}_{account_index}", help="Friendly name for this account.")
            numeric_input(columns[1], "Balance", account.balance, min_value=float(constants.UI_MIN_MONEY), step=constants.UI_MONEY_STEP, key=f"balance_{person_index}_{account_index}", help_text="Current balance in the selected currency.")
            numeric_input(columns[2], "Cont.", account.contribution_percent, min_value=float(constants.UI_MIN_PERCENT), max_value=float(constants.UI_MAX_PERCENT), step=constants.UI_PERCENT_STEP, key=f"contribution_percent_{person_index}_{account_index}", help_text="Share of annual new contributions as a decimal, for example 0.25. Each person's accounts must sum to 1.")
            columns[3].selectbox("Currency", currencies, key=f"account_currency_{person_index}_{account_index}", help="Currency used for this account's balance.")
            numeric_input(columns[4], "Pre-ret.", account.return_rate_pre_retirement, min_value=float(constants.UI_MIN_RATE), max_value=float(constants.UI_MAX_RATE), step=constants.UI_PERCENT_STEP, key=f"return_rate_pre_retirement_{person_index}_{account_index}", help_text="Nominal annual return while the person is still working.")
            numeric_input(columns[5], "Post-ret.", account.return_rate_post_retirement, min_value=float(constants.UI_MIN_RATE), max_value=float(constants.UI_MAX_RATE), step=constants.UI_PERCENT_STEP, key=f"return_rate_post_retirement_{person_index}_{account_index}", help_text="Nominal annual return after retirement begins.")
            if columns[6].button("×", key=f"remove_account_{person_index}_{account_index}", help="Remove this account from the plan."):
                st.session_state[f"remove_account_{person_index}_{account_index}"] = True
                st.rerun()

        # Check if any account remove button was pressed
        for account_index in range(len(person.accounts)):
            if st.session_state.get(f"remove_account_{person_index}_{account_index}", False):
                st.session_state[f"remove_account_{person_index}_{account_index}"] = False
                # Mark account for removal
                st.session_state[f"_remove_account_{person_index}"] = account_index
                break

        error = calculator.person_contribution_allocation_error(person)
        if error:
            st.error(error)
        if st.button("Add account", key=f"add_account_{person_index}", help="Create another account for this person."):
            next_index = len(person.accounts)
            st.session_state[f"balance_{person_index}_{next_index}"] = constants.UI_MIN_MONEY
            st.session_state[f"account_name_{person_index}_{next_index}"] = "New account"
            st.session_state[f"account_currency_{person_index}_{next_index}"] = currencies[0]
            st.session_state[f"return_rate_pre_retirement_{person_index}_{next_index}"] = constants.DEFAULT_EXPECTED_RETURN
            st.session_state[f"return_rate_post_retirement_{person_index}_{next_index}"] = constants.DEFAULT_EXPECTED_RETURN
            st.session_state[f"contribution_percent_{person_index}_{next_index}"] = constants.DEFAULT_CONTRIBUTION_PERCENT
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="Retirement Calculator", page_icon="📈", layout="wide")
    st.title("Retirement Calculator")
    st.caption("A configurable long-range view of income, taxes, and portfolio durability.")
    
    # Initialize session state with default Config if not present.
    # Do NOT call sync_session_state_from_config here — widget defaults are handled
    # by each widget's value= parameter, and we avoid duplicate session_state entries.
    if "config" not in st.session_state:
        default_cfg = Config.default()
        st.session_state.config = default_cfg.to_json()
        st.session_state.currencies = list(default_cfg.currencies.keys())
    
    # Rebuild Config from session_state (which has been updated by widgets)
    config = config_from_session_state(st.session_state)
    config = calculator.prepare_config(config)
    currencies = currency_options(config)

    with st.sidebar:
        st.header("Plan assumptions")
        numeric_input(st.sidebar, "Inflation rate", config.assumptions.inflation_rate, min_value=float(constants.UI_MIN_INFLATION), max_value=float(constants.UI_MAX_PERCENT), step=constants.UI_PERCENT_STEP, key="inflation_rate")
        numeric_input(st.sidebar, "Start year", float(config.assumptions.start_year), min_value=float(constants.UI_MIN_YEAR), max_value=float(constants.UI_MAX_YEAR), step=1.0, key="start_year")
        numeric_input(st.sidebar, "End year", float(config.assumptions.end_year), min_value=float(constants.UI_MIN_YEAR), max_value=float(constants.UI_MAX_YEAR), step=1.0, key="end_year")
        # Retirement year slider: key binds to session_state. Use _read_int to
        # safely read the value (it handles empty strings and tuples that Streamlit
        # can store when the slider is updated). Clamp the value if it drifts
        # outside the current year range; never pre-populate the key.
        slider_min = int(config.assumptions.start_year)
        slider_max = int(config.assumptions.end_year)
        saved_int = _read_int(st.session_state, "retirement_year", int(config.assumptions.retirement_year))
        clamped = max(slider_min, min(saved_int, slider_max))
        if clamped != saved_int:
            st.session_state["retirement_year"] = clamped
        st.sidebar.slider(
            "Retirement year",
            min_value=slider_min,
            max_value=slider_max,
            step=1,
            key="retirement_year",
            help="Year at which the plan transitions from accumulation to retirement.",
        )
        st.selectbox("Display currency", currencies, index=currencies.index(config.display_currency), key="display_currency")
        with st.expander("Exchange rates (1 unit in currency = USD)"):
            for currency in currencies:
                numeric_input(st, currency, float(config.currencies.get(currency, 1.0)), min_value=float(constants.UI_MIN_EXCHANGE_RATE), step=constants.UI_EXCHANGE_RATE_STEP, key=f"exchange_rate_{currency}")
        st.divider()
        st.header("Plan files")
        uploaded = st.file_uploader("Load JSON plan", type="json")
        if uploaded is not None and st.button("Load uploaded plan"):
            loaded_config = calculator.prepare_config(Config.from_json(uploaded.read().decode("utf-8")))
            # Clear all widget state keys and reinitialize
            for key in list(st.session_state.keys()):
                if str(key).startswith(("inflation_rate", "start_year", "end_year", "retirement_year", "display_currency", "exchange_rate_",
                                  "person_name_", "base_income_", "base_income_currency_", "income_growth_", "annual_expense",
                                  "tax_bracket_", "account_name_", "balance_", "contribution_percent_", "account_currency_",
                                  "return_rate_pre_retirement_", "return_rate_post_retirement_", "add_account_", "remove_account_")):
                    st.session_state.pop(key, None)
            sync_session_state_from_config(loaded_config, st.session_state)
            st.session_state.config = loaded_config.to_json()
            st.session_state.currencies = list(loaded_config.currencies.keys())
            st.rerun()
        st.download_button("Save plan as JSON", data=config.to_json(), file_name="retirement-plan.json", mime="application/json")

    st.subheader("People and accounts")
    for person_index, person in enumerate(config.people):
        render_person_editor(person_index, person, config)
    
    # Rebuild config from session_state after rendering editors
    config = config_from_session_state(st.session_state)
    config = calculator.prepare_config(config)
    
    columns = st.columns([1, 1, 4])
    if columns[0].button("Add person"):
        next_index = len(config.people)
        st.session_state[f"person_name_{next_index}"] = f"Person {next_index + 1}"
        st.session_state[f"base_income_{next_index}"] = str(constants.DEFAULT_BASE_INCOME)
        st.session_state[f"base_income_currency_{next_index}"] = constants.DEFAULT_CURRENCY
        st.session_state[f"annual_expense_{next_index}"] = str(constants.DEFAULT_ANNUAL_EXPENSE)
        st.session_state[f"annual_expense_post_retirement_{next_index}"] = str(constants.DEFAULT_ANNUAL_EXPENSE)
        st.session_state[f"annual_expense_currency_{next_index}"] = constants.DEFAULT_CURRENCY
        st.session_state[f"income_growth_{next_index}"] = str(constants.DEFAULT_INCOME_GROWTH)
        st.session_state[f"tax_bracket_{next_index}"] = constants.DEFAULT_TAX_BRACKET
        st.session_state.currencies = list(config.currencies.keys())
        st.rerun()
    if len(config.people) > 1 and columns[1].button("Remove last person"):
        last_index = len(config.people) - 1
        # Clear all keys for the last person
        for key in list(st.session_state.keys()):
            if str(key).startswith(f"person_name_{last_index}") or str(key).startswith(f"base_income_{last_index}") or \
               str(key).startswith(f"base_income_currency_{last_index}") or str(key).startswith(f"income_growth_{last_index}") or \
               str(key).startswith(f"annual_expense{last_index}") or str(key).startswith(f"tax_bracket_{last_index}") or \
               (f"_{last_index}_" in str(key) and ("account_" in str(key) or "balance_" in str(key) or "contribution_" in str(key) or "return_rate_" in str(key))):
                st.session_state.pop(key, None)
        st.rerun()

    allocation_errors = calculator.contribution_allocation_errors(config)
    holdings = calculator.account_summary(config)
    total_balance = float(holdings["Balance"].sum()) if not holdings.empty else 0.0
    total_accounts = sum(len(person.accounts) for person in config.people)
    display_currency = config.display_currency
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
    safe_year, _ = calculator.minimum_safe_retirement_year(config)
    if safe_year is None:
        if overall_projection is not None and calculator.year_money_runs_out(overall_projection) is None:
            metrics[3].metric("Minimum retirement year", "Now")
        else:
            metrics[3].metric("Minimum retirement year", "Never")
    else:
        metrics[3].metric("Minimum retirement year", str(safe_year))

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
