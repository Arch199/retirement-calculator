from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

import calculator
import constants
import models
import monte_carlo
import persistence


def format_money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def parse_money_input(
    raw: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if raw is None or isinstance(raw, bool):
        raise ValueError("Enter a numeric value.")
    if isinstance(raw, (int, float)):
        parsed = float(raw)
    else:
        cleaned = "".join(str(raw).strip().split()).replace(",", "")
        if cleaned in {"", "+", "-", ".", "+.", "-."}:
            raise ValueError("Enter a numeric value.")
        try:
            parsed = float(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid number '{raw}'.") from exc

    if not math.isfinite(parsed):
        raise ValueError("Value must be finite.")
    if min_value is not None and parsed < min_value:
        raise ValueError(f"Value must be at least {min_value:g}.")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"Value must be at most {max_value:g}.")
    return parsed


def currency_options(plan: models.RetirementPlan) -> list[str]:
    used = {plan.display_currency}
    used.update(plan.currencies.keys())
    for person in plan.people:
        used.add(person.base_income_currency)
        used.add(person.annual_expense_currency)
        for account in person.accounts:
            used.add(account.currency)
    return sorted(used)


def build_deterministic_chart(
    data: pd.DataFrame,
    *,
    currency: str,
    retirement_year: int,
    group_by: bool = False,
) -> alt.LayerChart:
    tooltip_fields = [
        alt.Tooltip("Year:Q", title="Year", format="d"),
        alt.Tooltip("Portfolio:Q", title=f"Portfolio ({currency})", format=",.0f"),
    ]
    if group_by:
        tooltip_fields.insert(1, alt.Tooltip("Group:N", title="Group"))

    base = alt.Chart(data).mark_line(point=True).encode(
        x=alt.X("Year:Q", title="Year", axis=alt.Axis(format="d", tickMinStep=1)),
        y=alt.Y(
            "Portfolio:Q",
            title=f"Portfolio ({currency})",
            scale=alt.Scale(zero=False),
            axis=alt.Axis(format=",.0f"),
        ),
        tooltip=tooltip_fields,
    )
    if group_by:
        base = base.encode(color="Group:N")

    rule = (
        alt.Chart(pd.DataFrame([{"Year": retirement_year}]))
        .mark_rule(strokeDash=[5, 4], color="#888888")
        .encode(
            x="Year:Q",
            tooltip=[alt.Tooltip("Year:Q", title="Retirement year", format="d")],
        )
    )
    return alt.layer(base, rule).interactive()


def build_monte_carlo_chart(
    mc_df: pd.DataFrame,
    det_df: pd.DataFrame,
    *,
    currency: str,
    retirement_year: int,
) -> alt.LayerChart:
    x_enc = alt.X("Year:Q", title="Year", axis=alt.Axis(format="d", tickMinStep=1))
    y_title = f"Portfolio ({currency})"
    y_axis = alt.Axis(format=",.0f")

    band_outer = alt.Chart(mc_df).mark_area(opacity=0.18, color="#4C78A8").encode(
        x=x_enc,
        y=alt.Y("P10:Q", title=y_title, scale=alt.Scale(zero=False), axis=y_axis),
        y2="P90:Q",
    )
    band_inner = alt.Chart(mc_df).mark_area(opacity=0.30, color="#4C78A8").encode(
        x=x_enc,
        y="P25:Q",
        y2="P75:Q",
    )
    median_line = alt.Chart(mc_df).mark_line(color="#1F4E79", strokeWidth=2.5, point=True).encode(
        x=x_enc,
        y="P50:Q",
        tooltip=[
            alt.Tooltip("Year:Q", title="Year", format="d"),
            alt.Tooltip("P10:Q", title=f"10th pct ({currency})", format=",.0f"),
            alt.Tooltip("P25:Q", title=f"25th pct ({currency})", format=",.0f"),
            alt.Tooltip("P50:Q", title=f"Median ({currency})", format=",.0f"),
            alt.Tooltip("P75:Q", title=f"75th pct ({currency})", format=",.0f"),
            alt.Tooltip("P90:Q", title=f"90th pct ({currency})", format=",.0f"),
        ],
    )
    det_line = alt.Chart(det_df).mark_line(color="#E45756", strokeDash=[5, 4], strokeWidth=2.0).encode(
        x=x_enc,
        y="Portfolio:Q",
        tooltip=[
            alt.Tooltip("Year:Q", title="Year", format="d"),
            alt.Tooltip("Portfolio:Q", title=f"Deterministic ({currency})", format=",.0f"),
        ],
    )
    rule = (
        alt.Chart(pd.DataFrame([{"Year": retirement_year}]))
        .mark_rule(strokeDash=[5, 4], color="#888888")
        .encode(
            x="Year:Q",
            tooltip=[alt.Tooltip("Year:Q", title="Retirement year", format="d")],
        )
    )
    return alt.layer(band_outer, band_inner, median_line, det_line, rule).interactive()


def build_max_expense_chart(
    det_df: pd.DataFrame,
    *,
    currency: str,
    retirement_year: int,
    display_units: models.DisplayUnits = models.DisplayUnits.REAL,
    mc_df: pd.DataFrame | None = None,
    target_success_rate: float | None = None,
) -> alt.LayerChart:
    x_enc = alt.X(
        "Retirement year:Q",
        title="Retirement year",
        axis=alt.Axis(format="d", tickMinStep=1),
    )
    y_title = f"Max annual expense ({currency})"
    y_axis = alt.Axis(format=",.0f")
    y_scale = alt.Scale(zero=False)
    unit_label = "real" if display_units is models.DisplayUnits.REAL else "nominal"

    layers: list[alt.Chart] = []
    ref_df = mc_df if (mc_df is not None and not mc_df.empty) else det_df
    det_valid = det_df.dropna(subset=["Max annual expense"])

    if mc_df is not None:
        mc_valid = mc_df.dropna(subset=["Max annual expense"])
        merged_df = mc_valid.merge(
            det_df[["Retirement year", "Max annual expense"]].rename(
                columns={"Max annual expense": "Det max annual expense"}
            ),
            on="Retirement year",
            how="left",
        )
        mc_label = (
            f"Monte Carlo ({target_success_rate:.0%} success, {currency})"
            if target_success_rate is not None
            else f"Monte Carlo ({currency})"
        )
        det_line = alt.Chart(det_valid).mark_line(color="#E45756", strokeDash=[5, 4], strokeWidth=2.0).encode(
            x=x_enc,
            y=alt.Y("Max annual expense:Q", title=y_title, scale=y_scale, axis=y_axis),
            tooltip=[
                alt.Tooltip("Retirement year:Q", title="Retirement year", format="d"),
                alt.Tooltip(
                    "Max annual expense:Q",
                    title=f"Deterministic ({currency}, {unit_label})",
                    format=",.0f",
                ),
            ],
        )
        mc_line = alt.Chart(merged_df).mark_line(color="#1F4E79", strokeWidth=2.5, point=True).encode(
            x=x_enc,
            y=alt.Y("Max annual expense:Q", title=y_title, scale=y_scale, axis=y_axis),
            tooltip=[
                alt.Tooltip("Retirement year:Q", title="Retirement year", format="d"),
                alt.Tooltip("Max annual expense:Q", title=mc_label, format=",.0f"),
                alt.Tooltip("Det max annual expense:Q", title=f"Deterministic ({currency})", format=",.0f"),
                alt.Tooltip("Configured annual expense:Q", title=f"Planned spending ({currency})", format=",.0f"),
            ],
        )
        layers.extend([det_line, mc_line])
    else:
        det_line = alt.Chart(det_valid).mark_line(color="#1F4E79", strokeWidth=2.5, point=True).encode(
            x=x_enc,
            y=alt.Y("Max annual expense:Q", title=y_title, scale=y_scale, axis=y_axis),
            tooltip=[
                alt.Tooltip("Retirement year:Q", title="Retirement year", format="d"),
                alt.Tooltip(
                    "Max annual expense:Q",
                    title=f"Max annual expense ({currency}, {unit_label})",
                    format=",.0f",
                ),
                alt.Tooltip("Configured annual expense:Q", title=f"Planned spending ({currency})", format=",.0f"),
            ],
        )
        layers.append(det_line)

    plan_line = alt.Chart(ref_df).mark_line(color="#54A24B", strokeDash=[4, 4], strokeWidth=1.8).encode(
        x=x_enc,
        y=alt.Y("Configured annual expense:Q", title=y_title, scale=y_scale, axis=y_axis),
        tooltip=[
            alt.Tooltip("Retirement year:Q", title="Retirement year", format="d"),
            alt.Tooltip("Configured annual expense:Q", title=f"Planned spending ({currency})", format=",.0f"),
        ],
    )
    layers.append(plan_line)

    if not ref_df.empty:
        min_yr = int(ref_df["Retirement year"].min())
        max_yr = int(ref_df["Retirement year"].max())
        if min_yr <= retirement_year <= max_yr:
            rule = (
                alt.Chart(pd.DataFrame([{"Retirement year": retirement_year}]))
                .mark_rule(strokeDash=[5, 4], color="#888888")
                .encode(
                    x="Retirement year:Q",
                    tooltip=[alt.Tooltip("Retirement year:Q", title="Selected retirement year", format="d")],
                )
            )
            layers.append(rule)

    return alt.layer(*layers).interactive()


def _units_invariant_cache_key(plan: models.RetirementPlan) -> str:
    return persistence.plan_to_json(replace(plan, display_units=models.DisplayUnits.REAL))


def _retirement_year_invariant_cache_key(plan: models.RetirementPlan) -> str:
    return persistence.plan_to_json(
        replace(
            plan,
            assumptions=replace(plan.assumptions, retirement_year=plan.assumptions.start_year),
            display_units=models.DisplayUnits.REAL,
        )
    )


@st.cache_data(show_spinner=False)
def _cached_project_retirement(plan_json: str) -> models.ProjectionResult:
    plan = persistence.plan_from_json(plan_json)
    return calculator.project_retirement(plan)


@st.cache_data(show_spinner=False)
def _cached_min_req_det_real(plan_json: str) -> float | None:
    plan = persistence.plan_from_json(plan_json)
    return calculator.minimum_required_portfolio_at_retirement(plan, models.DisplayUnits.REAL)


@st.cache_data(show_spinner=False)
def _cached_safe_year_det(plan_json: str) -> int | None:
    plan = persistence.plan_from_json(plan_json)
    return calculator.minimum_safe_retirement_year(plan)


@st.cache_data(show_spinner=False)
def _cached_max_expenses_det(plan_json: str) -> models.MaxExpenseByRetirementYearResult:
    plan = persistence.plan_from_json(plan_json)
    return calculator.maximum_post_retirement_expenses_by_retirement_year(plan)


@st.cache_data(show_spinner=False)
def _cached_run_monte_carlo(plan_json: str) -> models.MonteCarloResult:
    plan = persistence.plan_from_json(plan_json)
    return monte_carlo.run_monte_carlo(plan)


@st.cache_data(show_spinner=False)
def _cached_min_req_mc_real(plan_json: str) -> float | None:
    plan = persistence.plan_from_json(plan_json)
    return monte_carlo.minimum_required_portfolio_at_retirement_mc(plan, models.DisplayUnits.REAL)


@st.cache_data(show_spinner=False)
def _cached_safe_year_mc(plan_json: str) -> int | None:
    plan = persistence.plan_from_json(plan_json)
    return monte_carlo.minimum_safe_retirement_year_mc(plan)


@st.cache_data(show_spinner=False)
def _cached_max_expenses_mc(plan_json: str) -> models.MaxExpenseByRetirementYearResult:
    plan = persistence.plan_from_json(plan_json)
    return monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(plan)


def _money_text_input(
    container: Any,
    label: str,
    default_value: float,
    *,
    key: str,
    help_text: str | None = None,
    min_value: float | None = 0.0,
    error_context: str,
    parse_errors: list[str],
) -> float:
    raw = container.text_input(label, value=f"{default_value:,.0f}", key=key, help=help_text)
    try:
        return parse_money_input(raw, min_value=min_value)
    except ValueError as exc:
        parse_errors.append(f"{error_context} — {label}: {exc}")
        return default_value


def _rate_text_input(
    container: Any,
    label: str,
    default_value: float,
    *,
    key: str,
    help_text: str | None = None,
    min_value: float = constants.UI_MIN_EXCHANGE_RATE,
    error_context: str,
    parse_errors: list[str],
) -> float:
    raw = container.text_input(label, value=f"{default_value:g}", key=key, help=help_text)
    try:
        return parse_money_input(raw, min_value=min_value)
    except ValueError as exc:
        parse_errors.append(f"{error_context} — {label}: {exc}")
        return default_value


def _apply_even_contribution_split(person: models.Person) -> models.Person:
    count = len(person.accounts)
    if count == 0:
        return person
    share = 1.0 / count
    new_accounts: list[models.Account] = []
    running = 0.0
    for idx, acc in enumerate(person.accounts):
        pct = (1.0 - running) if idx == count - 1 else round(share, 6)
        running += pct
        new_accounts.append(
            models.Account(
                id=acc.id,
                name=acc.name,
                balance=acc.balance,
                cost_basis=acc.cost_basis,
                currency=acc.currency,
                return_rate_pre_retirement=acc.return_rate_pre_retirement,
                return_rate_post_retirement=acc.return_rate_post_retirement,
                volatility_pre_retirement=acc.volatility_pre_retirement,
                volatility_post_retirement=acc.volatility_post_retirement,
                contribution_percent=pct,
            )
        )
    return models.Person(
        id=person.id,
        name=person.name,
        base_income=person.base_income,
        base_income_currency=person.base_income_currency,
        annual_expense_pre_retirement=person.annual_expense_pre_retirement,
        annual_expense_post_retirement=person.annual_expense_post_retirement,
        annual_expense_currency=person.annual_expense_currency,
        income_growth=person.income_growth,
        tax_regime=person.tax_regime,
        accounts=tuple(new_accounts),
    )


def main() -> None:
    st.set_page_config(page_title="Retirement Calculator", page_icon="📈", layout="wide")
    st.title("Retirement Calculator")
    st.caption(
        "Strongly typed retirement planning with tracked cost basis, stacked capital gains tax, "
        "monthly withdrawals, real/nominal output, and toggleable Monte Carlo simulation."
    )

    if "plan" not in st.session_state:
        st.session_state["plan"] = constants.default_plan()
    if "plan_generation" not in st.session_state:
        st.session_state["plan_generation"] = 0

    plan: models.RetirementPlan = st.session_state["plan"]
    gen: int = st.session_state["plan_generation"]
    currencies = currency_options(plan)
    parse_errors: list[str] = []

    with st.sidebar:
        st.header("Plan assumptions")
        start_year = int(
            st.number_input(
                "Start year",
                min_value=constants.UI_MIN_YEAR,
                max_value=constants.UI_MAX_YEAR,
                value=int(plan.assumptions.start_year),
                step=1,
                key=f"g{gen}_start_year",
            )
        )
        end_year = int(
            st.number_input(
                "End year",
                min_value=constants.UI_MIN_YEAR,
                max_value=constants.UI_MAX_YEAR,
                value=int(plan.assumptions.end_year),
                step=1,
                key=f"g{gen}_end_year",
            )
        )

        if start_year == end_year:
            retirement_year = start_year
            st.info(f"Retirement year: {retirement_year} (single-year horizon)")
        elif start_year > end_year:
            retirement_year = plan.assumptions.retirement_year
            st.error(f"Start year ({start_year}) cannot be after end year ({end_year}).")
        else:
            ret_key = f"g{gen}_retirement_year"
            if ret_key not in st.session_state:
                st.session_state[ret_key] = min(end_year, max(start_year, int(plan.assumptions.retirement_year)))
            else:
                st.session_state[ret_key] = min(end_year, max(start_year, int(st.session_state[ret_key])))
            retirement_year = int(
                st.slider(
                    "Retirement year",
                    min_value=start_year,
                    max_value=end_year,
                    step=1,
                    key=ret_key,
                    help="Global year when accumulation ends and monthly retirement withdrawals begin.",
                )
            )

        inflation_pct = float(
            st.number_input(
                "Inflation rate (%)",
                min_value=constants.UI_MIN_INFLATION * 100.0,
                max_value=constants.UI_MAX_INFLATION * 100.0,
                value=plan.assumptions.inflation_rate * 100.0,
                step=0.25,
                format="%.2f",
                key=f"g{gen}_inflation_pct",
                help="Annual nominal inflation rate applied to expenses and tax brackets.",
            )
        )
        inflation_rate = inflation_pct / 100.0

        strategy_options = [
            "Per-person (own accounts first)",
            "Tax-optimal (shared household)",
        ]
        strategy_choice = str(
            st.selectbox(
                "Post-retirement withdrawal strategy",
                strategy_options,
                index=(
                    0
                    if plan.retirement_withdrawal_strategy is models.RetirementWithdrawalStrategy.PER_PERSON
                    else 1
                ),
                key=f"g{gen}_withdrawal_strategy",
                help=(
                    "Applies to post-retirement withdrawals only (does not affect pre-retirement accumulation). "
                    "'Per-person' draws from each person's own accounts first and spills over only if empty. "
                    "'Tax-optimal' pools household retirement spending and draws from expiring 0% capital-gains "
                    "brackets first, then permanent 0%-CGT accounts (e.g. HK), then lowest marginal CGT rate."
                ),
            )
        )
        withdrawal_strategy = (
            models.RetirementWithdrawalStrategy.PER_PERSON
            if strategy_choice == strategy_options[0]
            else models.RetirementWithdrawalStrategy.TAX_OPTIMAL
        )

        st.divider()
        st.header("Display")
        display_currency_idx = currencies.index(plan.display_currency) if plan.display_currency in currencies else 0
        display_currency = str(
            st.selectbox(
                "Display currency",
                currencies,
                index=display_currency_idx,
                key=f"g{gen}_display_currency",
            )
        )
        units_options = ["Today's dollars (real)", "Nominal (future) dollars"]
        units_choice = st.radio(
            "Display values in",
            units_options,
            index=0 if plan.display_units is models.DisplayUnits.REAL else 1,
            key=f"g{gen}_display_units",
            help="Rate inputs are nominal; choose whether projected outputs are adjusted to start-year purchasing power.",
        )
        display_units = (
            models.DisplayUnits.REAL
            if units_choice == units_options[0]
            else models.DisplayUnits.NOMINAL
        )

        new_currencies: dict[str, float] = {}
        with st.expander("Exchange rates (1 unit = USD)"):
            for code in currencies:
                new_currencies[code] = _rate_text_input(
                    st,
                    code,
                    float(plan.currencies.get(code, 1.0)),
                    key=f"g{gen}_fx_{code}",
                    error_context="Exchange rates",
                    parse_errors=parse_errors,
                )

        st.divider()
        st.header("Sequence-of-returns risk")
        mc_enabled = bool(
            st.checkbox(
                "Enable Monte Carlo simulation",
                value=plan.monte_carlo.enabled,
                key=f"g{gen}_mc_enabled",
            )
        )
        if mc_enabled:
            mc_target_pct = int(
                st.slider(
                    "Target success rate (%)",
                    min_value=50,
                    max_value=99,
                    value=int(round(plan.monte_carlo.target_success_rate * 100.0)),
                    step=1,
                    key=f"g{gen}_mc_target_pct",
                    help="Target probability of surviving through end year when solving minimum required portfolio and safe retirement year.",
                )
            )
            mc_sims = int(
                st.number_input(
                    "Simulations",
                    min_value=constants.UI_MIN_SIMULATIONS,
                    max_value=constants.UI_MAX_SIMULATIONS,
                    value=int(plan.monte_carlo.num_simulations),
                    step=50,
                    key=f"g{gen}_mc_sims",
                )
            )
            mc_seed = int(
                st.number_input(
                    "Random seed",
                    min_value=0,
                    max_value=999_999,
                    value=int(plan.monte_carlo.seed),
                    step=1,
                    key=f"g{gen}_mc_seed",
                )
            )
        else:
            mc_target_pct = int(round(plan.monte_carlo.target_success_rate * 100.0))
            mc_sims = int(plan.monte_carlo.num_simulations)
            mc_seed = int(plan.monte_carlo.seed)

        monte_carlo_cfg = models.MonteCarloConfig(
            enabled=mc_enabled,
            num_simulations=mc_sims,
            target_success_rate=mc_target_pct / 100.0,
            seed=mc_seed,
        )

        st.divider()
        st.header("Plan files")
        uploaded = st.file_uploader("Load JSON plan", type="json", key=f"g{gen}_uploader")
        if uploaded is not None and st.button("Load uploaded plan", key="load_plan_btn"):
            try:
                loaded_plan, migrated = persistence.load_plan_json(uploaded.getvalue().decode("utf-8"))
                st.session_state["plan"] = loaded_plan
                st.session_state["plan_generation"] = gen + 1
                if migrated:
                    st.session_state["migration_notice"] = (
                        "Migrated legacy v1 plan to the v2 schema (using default cost basis = current balance "
                        "and default return volatilities)."
                    )
                else:
                    st.session_state.pop("migration_notice", None)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load JSON plan: {exc}")

        if "migration_notice" in st.session_state:
            st.info(st.session_state["migration_notice"])

        download_slot = st.empty()

    st.subheader("People and accounts")
    regime_options = list(models.TaxRegimeId)
    regime_labels = [r.value for r in regime_options]

    updated_people: list[models.Person] = []
    pending_action: tuple[str, str | None] | None = None

    for person_index, person in enumerate(plan.people):
        p_label = person.name.strip() or f"Person {person_index + 1}"
        with st.expander(f"{p_label} · {len(person.accounts)} account(s)", expanded=person_index == 0):
            top_cols = st.columns([3, 1.8, 0.8])
            p_name = str(
                top_cols[0].text_input(
                    "Person name",
                    value=person.name,
                    key=f"g{gen}_p_{person.id}_name",
                )
            )
            regime_idx = regime_options.index(person.tax_regime)
            selected_regime_label = str(
                top_cols[1].selectbox(
                    "Tax regime",
                    regime_labels,
                    index=regime_idx,
                    key=f"g{gen}_p_{person.id}_tax_regime",
                    help="Code-defined tax rules (US Single 2026 includes $16,100 std deduction + LTCG; HK includes HKD 132,000 allowance, standard-rate cap, and 0% CGT).",
                )
            )
            tax_regime = models.TaxRegimeId(selected_regime_label)
            if len(plan.people) > 1 and top_cols[2].button("Remove person", key=f"g{gen}_del_person_{person.id}"):
                pending_action = ("del_person", person.id)

            inc_cols = st.columns([1.3, 0.8, 1.2])
            base_income = _money_text_input(
                inc_cols[0],
                "Base income",
                person.base_income,
                key=f"g{gen}_p_{person.id}_income",
                help_text="Annual pre-tax salary at start year.",
                error_context=p_label,
                parse_errors=parse_errors,
            )
            inc_ccy_idx = currencies.index(person.base_income_currency) if person.base_income_currency in currencies else 0
            base_income_currency = str(
                inc_cols[1].selectbox(
                    "Income currency",
                    currencies,
                    index=inc_ccy_idx,
                    key=f"g{gen}_p_{person.id}_income_ccy",
                )
            )
            income_growth_pct = float(
                inc_cols[2].number_input(
                    "Nominal income growth (%)",
                    min_value=constants.UI_MIN_RATE * 100.0,
                    max_value=constants.UI_MAX_RATE * 100.0,
                    value=person.income_growth * 100.0,
                    step=0.25,
                    format="%.2f",
                    key=f"g{gen}_p_{person.id}_income_growth_pct",
                )
            )

            exp_cols = st.columns([1.3, 1.3, 0.8])
            exp_pre = _money_text_input(
                exp_cols[0],
                "Pre-ret. expense",
                person.annual_expense_pre_retirement,
                key=f"g{gen}_p_{person.id}_exp_pre",
                help_text="Annual spending before retirement (start-year dollars, grows with inflation).",
                error_context=p_label,
                parse_errors=parse_errors,
            )
            exp_post = _money_text_input(
                exp_cols[1],
                "Post-ret. expense",
                person.annual_expense_post_retirement,
                key=f"g{gen}_p_{person.id}_exp_post",
                help_text="Annual after-tax spending in retirement (start-year dollars, grows with inflation).",
                error_context=p_label,
                parse_errors=parse_errors,
            )
            exp_ccy_idx = currencies.index(person.annual_expense_currency) if person.annual_expense_currency in currencies else 0
            expense_currency = str(
                exp_cols[2].selectbox(
                    "Expense currency",
                    currencies,
                    index=exp_ccy_idx,
                    key=f"g{gen}_p_{person.id}_exp_ccy",
                )
            )

            st.markdown("**Taxable brokerage accounts**")
            updated_accounts: list[models.Account] = []
            for acc in person.accounts:
                acc_ctx = f"{p_label} / {acc.name}"
                with st.container(border=True):
                    row1 = st.columns([1.5, 1.1, 1.1, 0.8, 0.4])
                    acc_name = str(
                        row1[0].text_input(
                            "Account name",
                            value=acc.name,
                            key=f"g{gen}_a_{acc.id}_name",
                        )
                    )
                    acc_bal = _money_text_input(
                        row1[1],
                        "Balance",
                        acc.balance,
                        key=f"g{gen}_a_{acc.id}_balance",
                        error_context=acc_ctx,
                        parse_errors=parse_errors,
                    )
                    acc_basis = _money_text_input(
                        row1[2],
                        "Cost basis",
                        acc.cost_basis,
                        key=f"g{gen}_a_{acc.id}_cost_basis",
                        help_text=(
                            "Original purchase cost (principal) of holdings in this account in its native currency. "
                            "Only gains above cost basis are subject to capital gains tax on withdrawal; set equal "
                            "to Balance if unsure."
                        ),
                        error_context=acc_ctx,
                        parse_errors=parse_errors,
                    )
                    acc_ccy_idx = currencies.index(acc.currency) if acc.currency in currencies else 0
                    acc_ccy = str(
                        row1[3].selectbox(
                            "Currency",
                            currencies,
                            index=acc_ccy_idx,
                            key=f"g{gen}_a_{acc.id}_ccy",
                        )
                    )
                    if row1[4].button("×", key=f"g{gen}_del_acc_{acc.id}", help="Remove this account."):
                        pending_action = ("del_acc", acc.id)

                    row2_widths = [1.0, 1.1, 1.1, 1.1, 1.1] if mc_enabled else [1.0, 1.2, 1.2]
                    row2 = st.columns(row2_widths)
                    contrib_pct = float(
                        row2[0].number_input(
                            "Contribution (%)",
                            min_value=0.0,
                            max_value=100.0,
                            value=acc.contribution_percent * 100.0,
                            step=5.0,
                            format="%.2f",
                            key=f"g{gen}_a_{acc.id}_contrib_pct",
                        )
                    )
                    ret_pre_pct = float(
                        row2[1].number_input(
                            "Pre-ret. return (%)",
                            min_value=constants.UI_MIN_RATE * 100.0,
                            max_value=constants.UI_MAX_RATE * 100.0,
                            value=acc.return_rate_pre_retirement * 100.0,
                            step=0.5,
                            format="%.2f",
                            key=f"g{gen}_a_{acc.id}_ret_pre_pct",
                            help=(
                                "Expected nominal compound annual total return (geometric mean / CAGR, "
                                "including reinvested dividends net of any dividend tax/withholding drag) "
                                "before retirement."
                            ),
                        )
                    )
                    ret_post_pct = float(
                        row2[2].number_input(
                            "Post-ret. return (%)",
                            min_value=constants.UI_MIN_RATE * 100.0,
                            max_value=constants.UI_MAX_RATE * 100.0,
                            value=acc.return_rate_post_retirement * 100.0,
                            step=0.5,
                            format="%.2f",
                            key=f"g{gen}_a_{acc.id}_ret_post_pct",
                            help=(
                                "Expected nominal compound annual total return (geometric mean / CAGR, "
                                "including reinvested dividends net of any dividend tax/withholding drag) "
                                "in retirement."
                            ),
                        )
                    )
                    if mc_enabled:
                        vol_pre_pct = float(
                            row2[3].number_input(
                                "Pre-ret. volatility (%)",
                                min_value=constants.UI_MIN_VOLATILITY * 100.0,
                                max_value=constants.UI_MAX_VOLATILITY * 100.0,
                                value=acc.volatility_pre_retirement * 100.0,
                                step=1.0,
                                format="%.2f",
                                key=f"g{gen}_a_{acc.id}_vol_pre_pct",
                            )
                        )
                        vol_post_pct = float(
                            row2[4].number_input(
                                "Post-ret. volatility (%)",
                                min_value=constants.UI_MIN_VOLATILITY * 100.0,
                                max_value=constants.UI_MAX_VOLATILITY * 100.0,
                                value=acc.volatility_post_retirement * 100.0,
                                step=1.0,
                                format="%.2f",
                                key=f"g{gen}_a_{acc.id}_vol_post_pct",
                            )
                        )
                    else:
                        vol_pre_pct = acc.volatility_pre_retirement * 100.0
                        vol_post_pct = acc.volatility_post_retirement * 100.0

                    updated_accounts.append(
                        models.Account(
                            id=acc.id,
                            name=acc_name,
                            balance=acc_bal,
                            cost_basis=acc_basis,
                            currency=acc_ccy,
                            return_rate_pre_retirement=ret_pre_pct / 100.0,
                            return_rate_post_retirement=ret_post_pct / 100.0,
                            volatility_pre_retirement=vol_pre_pct / 100.0,
                            volatility_post_retirement=vol_post_pct / 100.0,
                            contribution_percent=contrib_pct / 100.0,
                        )
                    )

            btn_cols = st.columns([1.2, 1.5, 4])
            if btn_cols[0].button("Add account", key=f"g{gen}_add_acc_{person.id}"):
                pending_action = ("add_acc", person.id)
            if updated_accounts and not math.isclose(
                sum(a.contribution_percent for a in updated_accounts), 1.0, rel_tol=0.0, abs_tol=1e-6
            ):
                if btn_cols[1].button("Split contributions evenly", key=f"g{gen}_split_{person.id}"):
                    pending_action = ("split_acc", person.id)

            updated_people.append(
                models.Person(
                    id=person.id,
                    name=p_name,
                    base_income=base_income,
                    base_income_currency=base_income_currency,
                    annual_expense_pre_retirement=exp_pre,
                    annual_expense_post_retirement=exp_post,
                    annual_expense_currency=expense_currency,
                    income_growth=income_growth_pct / 100.0,
                    tax_regime=tax_regime,
                    accounts=tuple(updated_accounts),
                )
            )

    if st.button("Add person", key="add_person_btn"):
        pending_action = ("add_person", None)

    current_plan = models.RetirementPlan(
        assumptions=models.Assumptions(
            inflation_rate=inflation_rate,
            start_year=start_year,
            retirement_year=retirement_year,
            end_year=end_year,
        ),
        display_currency=display_currency,
        display_units=display_units,
        currencies=new_currencies,
        people=tuple(updated_people),
        monte_carlo=monte_carlo_cfg,
        retirement_withdrawal_strategy=withdrawal_strategy,
    )

    if pending_action is not None:
        action, target_id = pending_action
        people_list = list(current_plan.people)
        bump_generation = False

        if action == "add_person":
            people_list.append(
                models.Person(
                    id=models.new_id("person"),
                    name=f"Person {len(people_list) + 1}",
                    base_income=constants.DEFAULT_BASE_INCOME,
                    base_income_currency=display_currency,
                    annual_expense_pre_retirement=constants.DEFAULT_ANNUAL_EXPENSE_PRE_RETIREMENT,
                    annual_expense_post_retirement=constants.DEFAULT_ANNUAL_EXPENSE_POST_RETIREMENT,
                    annual_expense_currency=display_currency,
                    income_growth=constants.DEFAULT_INCOME_GROWTH,
                    tax_regime=constants.DEFAULT_TAX_REGIME,
                    accounts=(),
                )
            )
        elif action == "del_person" and target_id is not None and len(people_list) > 1:
            people_list = [p for p in people_list if p.id != target_id]
        elif action == "add_acc" and target_id is not None:
            for idx, p in enumerate(people_list):
                if p.id == target_id:
                    contrib = 1.0 if len(p.accounts) == 0 else 0.0
                    new_acc = models.Account(
                        id=models.new_id("account"),
                        name=f"Account {len(p.accounts) + 1}",
                        balance=0.0,
                        cost_basis=0.0,
                        currency=display_currency,
                        return_rate_pre_retirement=constants.DEFAULT_RETURN_PRE_RETIREMENT,
                        return_rate_post_retirement=constants.DEFAULT_RETURN_POST_RETIREMENT,
                        volatility_pre_retirement=constants.DEFAULT_VOLATILITY_PRE_RETIREMENT,
                        volatility_post_retirement=constants.DEFAULT_VOLATILITY_POST_RETIREMENT,
                        contribution_percent=contrib,
                    )
                    people_list[idx] = models.Person(
                        id=p.id,
                        name=p.name,
                        base_income=p.base_income,
                        base_income_currency=p.base_income_currency,
                        annual_expense_pre_retirement=p.annual_expense_pre_retirement,
                        annual_expense_post_retirement=p.annual_expense_post_retirement,
                        annual_expense_currency=p.annual_expense_currency,
                        income_growth=p.income_growth,
                        tax_regime=p.tax_regime,
                        accounts=p.accounts + (new_acc,),
                    )
                    break
        elif action == "del_acc" and target_id is not None:
            for idx, p in enumerate(people_list):
                if any(a.id == target_id for a in p.accounts):
                    people_list[idx] = models.Person(
                        id=p.id,
                        name=p.name,
                        base_income=p.base_income,
                        base_income_currency=p.base_income_currency,
                        annual_expense_pre_retirement=p.annual_expense_pre_retirement,
                        annual_expense_post_retirement=p.annual_expense_post_retirement,
                        annual_expense_currency=p.annual_expense_currency,
                        income_growth=p.income_growth,
                        tax_regime=p.tax_regime,
                        accounts=tuple(a for a in p.accounts if a.id != target_id),
                    )
                    break
        elif action == "split_acc" and target_id is not None:
            for idx, p in enumerate(people_list):
                if p.id == target_id:
                    people_list[idx] = _apply_even_contribution_split(p)
                    bump_generation = True
                    break

        st.session_state["plan"] = models.RetirementPlan(
            assumptions=current_plan.assumptions,
            display_currency=current_plan.display_currency,
            display_units=current_plan.display_units,
            currencies=current_plan.currencies,
            people=tuple(people_list),
            monte_carlo=current_plan.monte_carlo,
            retirement_withdrawal_strategy=current_plan.retirement_withdrawal_strategy,
        )
        if bump_generation:
            st.session_state["plan_generation"] = gen + 1
        st.rerun()

    st.session_state["plan"] = current_plan

    with download_slot:
        st.download_button(
            "Save plan as JSON",
            data=persistence.plan_to_json(current_plan),
            file_name="retirement-plan.json",
            mime="application/json",
            key="save_plan_btn",
        )

    validation_errors = parse_errors + models.validate_plan(current_plan)
    if validation_errors:
        for err in validation_errors:
            st.error(err)
        return

    units_key = _units_invariant_cache_key(current_plan)
    ret_year_key = _retirement_year_invariant_cache_key(current_plan)
    holdings = calculator.account_summary(current_plan)
    starting_portfolio = sum(row.balance_display for row in holdings)
    det_result = _cached_project_retirement(units_key)
    det_overall_df = det_result.to_dataframe(display_units)

    units_desc = (
        f"Today's dollars (inflation-adjusted to {current_plan.assumptions.start_year})"
        if display_units is models.DisplayUnits.REAL
        else "Nominal (future) dollars"
    )
    st.caption(f"All projected monetary outputs are in **{display_currency}** — **{units_desc}**.")

    if not current_plan.monte_carlo.enabled:
        min_req_real = _cached_min_req_det_real(units_key)
        if min_req_real is not None and display_units is models.DisplayUnits.NOMINAL:
            ret_offset = current_plan.assumptions.retirement_year - current_plan.assumptions.start_year
            min_req = min_req_real * ((1.0 + current_plan.assumptions.inflation_rate) ** ret_offset)
        else:
            min_req = min_req_real
        safe_year = _cached_safe_year_det(ret_year_key)
        ending_balance = float(det_overall_df.iloc[-1]["Portfolio"])

        cols = st.columns(4)
        cols[0].metric("Starting portfolio", format_money(starting_portfolio, display_currency))
        if det_result.year_money_runs_out is not None:
            cols[1].metric("Projected ending portfolio", f"Runs out {det_result.year_money_runs_out}")
        else:
            delta_val = format_money(ending_balance - starting_portfolio, display_currency) if display_units is models.DisplayUnits.REAL else None
            cols[1].metric("Projected ending portfolio", format_money(ending_balance, display_currency), delta=delta_val)
        cols[2].metric(
            "Minimum required at retirement",
            format_money(min_req, display_currency) if min_req is not None else "Infeasible",
        )
        cols[3].metric(
            "Earliest safe retirement year",
            str(safe_year) if safe_year is not None else "Never",
        )

        st.subheader("Portfolio projection")
        grouping = st.selectbox("Projection grouping", ["Overall", "Person", "Account"], key="det_grouping")
        if grouping == "Overall":
            chart = build_deterministic_chart(
                det_overall_df[["Year", "Portfolio"]],
                currency=display_currency,
                retirement_year=current_plan.assumptions.retirement_year,
            )
            display_df = det_overall_df
        else:
            grouped_df = det_result.to_dataframe(display_units, group_by=grouping)
            chart = build_deterministic_chart(
                grouped_df[["Year", "Group", "Portfolio"]],
                currency=display_currency,
                retirement_year=current_plan.assumptions.retirement_year,
                group_by=True,
            )
            display_df = grouped_df

        st.altair_chart(chart, width="stretch")
        money_cols = display_df.select_dtypes(include="number").columns.difference(["Year"])
        st.dataframe(
            display_df.style.format({col: f"{display_currency} {{:,.0f}}" for col in money_cols}),
            width="stretch",
            hide_index=True,
        )
    else:
        mc_result = _cached_run_monte_carlo(units_key)
        mc_df = mc_result.to_percentile_dataframe(display_units)
        min_req_mc_real = _cached_min_req_mc_real(units_key)
        if min_req_mc_real is not None and display_units is models.DisplayUnits.NOMINAL:
            ret_offset = current_plan.assumptions.retirement_year - current_plan.assumptions.start_year
            min_req_mc = min_req_mc_real * ((1.0 + current_plan.assumptions.inflation_rate) ** ret_offset)
        else:
            min_req_mc = min_req_mc_real
        safe_year_mc = _cached_safe_year_mc(ret_year_key)
        median_end = float(mc_df.iloc[-1]["P50"])

        cols = st.columns(5)
        cols[0].metric("Starting portfolio", format_money(starting_portfolio, display_currency))
        cols[1].metric("Success rate", f"{mc_result.success_rate:.1%}")
        cols[2].metric("Median ending portfolio", format_money(median_end, display_currency))
        cols[3].metric(
            "Minimum required at retirement",
            format_money(min_req_mc, display_currency) if min_req_mc is not None else "Infeasible",
        )
        cols[4].metric(
            "Earliest safe retirement year",
            str(safe_year_mc) if safe_year_mc is not None else "Never",
        )

        st.subheader("Monte Carlo portfolio projection")
        st.caption(
            f"Shaded bands show 10th–90th and 25th–75th percentiles across {current_plan.monte_carlo.num_simulations} "
            f"simulations; dashed red line shows the deterministic baseline."
        )
        mc_chart = build_monte_carlo_chart(
            mc_df,
            det_overall_df[["Year", "Portfolio"]],
            currency=display_currency,
            retirement_year=current_plan.assumptions.retirement_year,
        )
        st.altair_chart(mc_chart, width="stretch")

        mc_money_cols = ["P10", "P25", "P50", "P75", "P90"]
        st.dataframe(
            mc_df.style.format({col: f"{display_currency} {{:,.0f}}" for col in mc_money_cols}),
            width="stretch",
            hide_index=True,
        )

        with st.expander("Deterministic annual cash-flow breakdown"):
            det_money_cols = det_overall_df.select_dtypes(include="number").columns.difference(["Year"])
            st.dataframe(
                det_overall_df.style.format({col: f"{display_currency} {{:,.0f}}" for col in det_money_cols}),
                width="stretch",
                hide_index=True,
            )

    st.subheader("Maximum sustainable post-retirement expenses")
    det_max_res = _cached_max_expenses_det(ret_year_key)
    det_max_df = det_max_res.to_dataframe(display_units)

    max_exp_units_label = (
        f"today's ({start_year}) dollars"
        if display_units is models.DisplayUnits.REAL
        else "retirement-year nominal dollars"
    )
    if not current_plan.monte_carlo.enabled:
        st.caption(
            f"Maximum combined annual household post-retirement spending (in {max_exp_units_label}) "
            f"that survives through {end_year} by retirement year. "
            f"Dashed green line shows planned post-retirement spending; dashed gray line marks selected retirement year."
        )
    else:
        st.caption(
            f"Solid blue line shows maximum combined annual household post-retirement spending "
            f"(in {max_exp_units_label}) achieving at least {current_plan.monte_carlo.target_success_rate:.0%} "
            f"Monte Carlo success through {end_year}; dashed red line shows the deterministic baseline and "
            f"dashed green line shows planned post-retirement spending."
        )

    if start_year == end_year:
        range_start, range_end = start_year, end_year
    else:
        range_key = f"g{gen}_max_exp_year_range"
        if range_key not in st.session_state:
            st.session_state[range_key] = (start_year, end_year)
        else:
            prev_lo, prev_hi = st.session_state[range_key]
            clamped_lo = min(end_year, max(start_year, int(prev_lo)))
            clamped_hi = min(end_year, max(clamped_lo, int(prev_hi)))
            st.session_state[range_key] = (clamped_lo, clamped_hi)
        range_start, range_end = st.slider(
            "Retirement year range",
            min_value=start_year,
            max_value=end_year,
            step=1,
            key=range_key,
            help="Zoom into a retirement-year window (retiring near end year causes sustainable annual spending to spike sharply).",
        )

    det_max_filtered = det_max_df[
        (det_max_df["Retirement year"] >= range_start) & (det_max_df["Retirement year"] <= range_end)
    ]

    if not current_plan.monte_carlo.enabled:
        mc_max_filtered: pd.DataFrame | None = None
        target_rate_for_chart: float | None = None
        max_exp_table_df = det_max_filtered.rename(columns={"Configured annual expense": "Planned annual expense"})
        has_any_feasible = bool(det_max_filtered["Max annual expense"].notna().any())
    else:
        mc_max_res = _cached_max_expenses_mc(ret_year_key)
        mc_max_df = mc_max_res.to_dataframe(display_units)
        mc_max_filtered = mc_max_df[
            (mc_max_df["Retirement year"] >= range_start) & (mc_max_df["Retirement year"] <= range_end)
        ]
        target_rate_for_chart = current_plan.monte_carlo.target_success_rate
        max_exp_table_df = mc_max_filtered.rename(
            columns={
                "Max annual expense": "Monte Carlo max annual expense",
                "Configured annual expense": "Planned annual expense",
            }
        ).merge(
            det_max_filtered[["Retirement year", "Max annual expense"]].rename(
                columns={"Max annual expense": "Deterministic max annual expense"}
            ),
            on="Retirement year",
            how="left",
        )
        has_any_feasible = bool(
            mc_max_filtered["Max annual expense"].notna().any()
            or det_max_filtered["Max annual expense"].notna().any()
        )

    if not has_any_feasible:
        st.warning("No retirement year in the selected range survives pre-retirement accumulation.")
    else:
        max_exp_chart = build_max_expense_chart(
            det_max_filtered,
            currency=display_currency,
            retirement_year=current_plan.assumptions.retirement_year,
            display_units=display_units,
            mc_df=mc_max_filtered,
            target_success_rate=target_rate_for_chart,
        )
        st.altair_chart(max_exp_chart, width="stretch")

    with st.expander("Maximum annual post-retirement expenses by retirement year"):
        exp_money_cols = max_exp_table_df.select_dtypes(include="number").columns.difference(["Retirement year"])
        st.dataframe(
            max_exp_table_df.style.format(
                {col: f"{display_currency} {{:,.0f}}" for col in exp_money_cols},
                na_rep="Infeasible",
            ),
            width="stretch",
            hide_index=True,
        )

    st.subheader("Current holdings")
    if not holdings:
        st.info("Add an account to see holdings rollups.")
    else:
        holdings_df = pd.DataFrame(
            [
                {
                    "Person": row.person_name,
                    "Account": row.account_name,
                    "Native balance": row.native_balance,
                    "Native cost basis": row.native_cost_basis,
                    "Currency": row.currency,
                    f"Balance ({display_currency})": row.balance_display,
                    f"Unrealized gain ({display_currency})": row.unrealized_gain_display,
                    "Contribution": row.contribution_percent,
                    "Pre-ret. return": row.return_rate_pre_retirement,
                    "Post-ret. return": row.return_rate_post_retirement,
                    "Pre-ret. volatility": row.volatility_pre_retirement,
                    "Post-ret. volatility": row.volatility_post_retirement,
                }
                for row in holdings
            ]
        )
        holdings_grouping = st.selectbox("Holdings grouping", ["Account", "Person"], key="holdings_grouping")
        if holdings_grouping == "Person":
            grouped_h = holdings_df.groupby("Person", as_index=False)[
                [f"Balance ({display_currency})", f"Unrealized gain ({display_currency})"]
            ].sum()
            st.dataframe(
                grouped_h.style.format(
                    {
                        f"Balance ({display_currency})": f"{display_currency} {{:,.0f}}",
                        f"Unrealized gain ({display_currency})": f"{display_currency} {{:,.0f}}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            if not mc_enabled:
                holdings_df = holdings_df.drop(columns=["Pre-ret. volatility", "Post-ret. volatility"])
            fmt_map = {
                "Native balance": "{:,.0f}",
                "Native cost basis": "{:,.0f}",
                f"Balance ({display_currency})": f"{display_currency} {{:,.0f}}",
                f"Unrealized gain ({display_currency})": f"{display_currency} {{:,.0f}}",
                "Contribution": "{:.1%}",
                "Pre-ret. return": "{:.2%}",
                "Post-ret. return": "{:.2%}",
                "Pre-ret. volatility": "{:.2%}",
                "Post-ret. volatility": "{:.2%}",
            }
            active_fmt = {k: v for k, v in fmt_map.items() if k in holdings_df.columns}
            st.dataframe(holdings_df.style.format(active_fmt), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
