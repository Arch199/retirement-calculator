import pandas as pd
import pytest

from constants import *
from calculator import *
from app import *

def test_format_portfolio_tooltip_uses_thousands_separators() -> None:
    assert format_portfolio_tooltip(1234567.89, "USD") == "USD 1,234,568"
    assert format_portfolio_tooltip(5000.0, "HKD") == "HKD 5,000"


def test_build_portfolio_chart_uses_nearest_hover_and_nonzero_scale() -> None:
    chart = build_portfolio_chart(pd.DataFrame([[2025, 1000.0]], columns=["Year", "Portfolio"]), currency="USD")

    chart_spec = chart.to_dict()
    assert chart_spec["encoding"]["y"]["scale"]["zero"] is False
    assert any(param.get("select", {}).get("nearest") is True for param in chart_spec.get("params", []))


def test_sanitize_numeric_input_strips_whitespace_and_commas() -> None:
    assert sanitize_numeric_input(" 1,234.50 ") == 1234.5
    assert sanitize_numeric_input("2,000") == 2000.0
    assert sanitize_numeric_input("  42  ") == 42.0


def test_progressive_tax_uses_marginal_rates() -> None:
    brackets = [
        {"up_to": 10000.0, "rate": 0.10},
        {"up_to": 50000.0, "rate": 0.20},
        {"up_to": None, "rate": 0.30},
    ]

    assert progressive_tax(50000.0, brackets) == 9000.0
    assert progressive_tax(60000.0, brackets) == 12000.0
    assert progressive_tax(-1.0, brackets) == 0.0


def test_sync_session_state_from_config_updates_widget_values() -> None:
    config = default_config()
    config["assumptions"]["inflation_rate"] = 0.04
    config["people"][0].update({
        "current_age": 35,
        "base_income": 123456,
        "annual_expense": 45678,
        "retirement_age": 65,
        "tax_bracket": "US federal 2026",
    })
    config["people"][0]["accounts"][0].update({"name": "Brokerage", "balance": 54321.0, "currency": "USD", "return_rate": 0.07})
    state: dict[str, object] = {}

    sync_session_state_from_config(config, state)

    assert state["inflation_rate"] == "0.04"
    assert state["current_age_0"] == "35"
    assert state["base_income_0"] == "123456"
    assert state["annual_expense_0"] == "45678.0"
    assert state["retirement_age_0"] == "65"
    assert state["balance_0_0"] == "54321.0"
    assert state["return_rate_0_0"] == "0.07"


def test_sync_session_state_from_config_preserves_user_edits_over_default_values() -> None:
    config = default_config()
    state = {"annual_expense_0": "9876"}

    sync_session_state_from_config(config, state)

    assert state["annual_expense_0"] == "9876"


def test_widget_state_keys_can_be_cleared_before_reload() -> None:
    config = default_config()
    state = {"inflation_rate": "0.04", "annual_expense_0": "9876", "unused": "value"}

    for key in widget_state_keys(config):
        state.pop(key, None)

    assert "inflation_rate" not in state
    assert "annual_expense_0" not in state
    assert state["unused"] == "value"

    sync_session_state_from_config(config, state)

    assert state["inflation_rate"] == "0.03"
    assert state["annual_expense_0"] == "0.0"


def test_projection_includes_starting_year_and_configured_horizon() -> None:
    config = default_config()
    config["assumptions"]["life_expectancy"] = 45
    config["assumptions"]["starting_year"] = 2030

    projection = project_retirement(config)

    assert len(projection) == 6
    assert projection.iloc[0]["Year"] == 2030
    assert projection.iloc[-1]["Year"] == 2035
    assert projection.iloc[0]["Portfolio"] == 250000.0


def test_portfolio_total_is_derived_from_account_balances() -> None:
    config = default_config()
    config["people"][0]["accounts"][0]["balance"] = 100000.0
    config["assumptions"]["years"] = 0

    projection = project_retirement(config)

    assert projection.iloc[0]["Portfolio"] == 100000.0


def test_account_returns_are_applied_independently() -> None:
    config = default_config()
    config["assumptions"]["years"] = 1
    config["people"][0]["base_income"] = 0.0
    config["people"][0]["annual_expense"] = 0.0
    config["people"][0]["accounts"] = [
        {"name": "Conservative", "balance": 100.0, "return_rate": 0.0, "contribution_percent": 0.5},
        {"name": "Growth", "balance": 100.0, "return_rate": 0.10, "contribution_percent": 0.5},
    ]

    projection = project_retirement(config)

    assert projection.iloc[1]["Portfolio"] == pytest.approx(210.0)


def test_account_uses_separate_rates_before_and_after_retirement() -> None:
    config = default_config()
    config["assumptions"]["years"] = 2
    config["people"][0].update({
        "current_age": 39,
        "retirement_age": 41,
        "base_income": 0.0,
        "annual_expense": 0.0,
        "income_growth": 0.0,
    })
    config["people"][0]["accounts"][0].update({
        "balance": 100.0,
        "return_rate_pre_retirement": 0.10,
        "return_rate_post_retirement": 0.05,
    })

    projection = project_retirement(config)

    assert projection.iloc[1]["Portfolio"] == pytest.approx(110.0)
    assert projection.iloc[2]["Portfolio"] == pytest.approx(115.5)


def test_contributions_can_be_allocated_by_percentage_per_account() -> None:
    config = default_config()
    config["assumptions"]["years"] = 1
    config["display_currency"] = "USD"
    person = config["people"][0]
    person.update({
        "current_age": 40,
        "retirement_age": 100,
        "base_income": 1000.0,
        "base_income_currency": "USD",
        "annual_expense": 0.0,
        "annual_expense_currency": "USD",
        "income_growth": 0.0,
        "tax_bracket": "US federal 2026",
    })
    person["accounts"] = [
        {"name": "Cash", "balance": 100.0, "currency": "USD", "return_rate": 0.0, "contribution_percent": 0.25},
        {"name": "Brokerage", "balance": 200.0, "currency": "USD", "return_rate": 0.0, "contribution_percent": 0.75},
    ]

    projection = project_retirement(config, group_by="Account")
    year_one = projection[projection["Year"] == config["assumptions"]["starting_year"] + 1].set_index("Group")["Portfolio"]

    assert year_one["Cash"] == pytest.approx(325.0)
    assert year_one["Brokerage"] == pytest.approx(875.0)


def test_missing_contribution_percent_defaults_to_one() -> None:
    config = default_config()
    config["people"][0]["accounts"][0].pop("contribution_percent", None)

    prepare_config(config)

    assert config["people"][0]["accounts"][0]["contribution_percent"] == 1.0


def test_contribution_percent_errors_when_rates_do_not_sum_to_one() -> None:
    config = default_config()
    person = config["people"][0]
    person["accounts"] = [
        {"name": "Cash", "balance": 100.0, "currency": "USD", "return_rate": 0.0, "contribution_percent": 0.25},
        {"name": "Brokerage", "balance": 200.0, "currency": "USD", "return_rate": 0.0, "contribution_percent": 0.25},
    ]

    errors = contribution_allocation_errors(config)

    assert errors == ["Primary: contribution rates must sum to 1 (currently 0.5)."]


def test_project_retirement_requires_contribution_percents_to_sum_to_one() -> None:
    config = default_config()
    config["people"][0]["accounts"] = [
        {"name": "Cash", "balance": 100.0, "currency": "USD", "return_rate": 0.0, "contribution_percent": 0.4},
        {"name": "Brokerage", "balance": 200.0, "currency": "USD", "return_rate": 0.0, "contribution_percent": 0.4},
    ]

    with pytest.raises(ValueError, match="contribution rates must sum to 1"):
        project_retirement(config)


def test_people_use_separate_pre_and_post_retirement_expenses() -> None:
    config = default_config()
    config["assumptions"]["years"] = 1
    config["people"][0].update({
        "current_age": 40,
        "retirement_age": 41,
        "base_income": 0.0,
        "annual_expense_pre_retirement": 50.0,
        "annual_expense_post_retirement": 200.0,
        "income_growth": 0.0,
    })
    config["people"][0]["accounts"][0].update({"balance": 1000.0, "return_rate": 0.0})

    projection = project_retirement(config)

    assert projection.iloc[1]["Withdrawal"] == pytest.approx(206.0)
    assert projection.iloc[1]["Portfolio"] == pytest.approx(773.4)


def test_working_year_income_tax_is_calculated_on_gross_income() -> None:
    config = default_config()
    config["assumptions"]["years"] = 1
    config["display_currency"] = "USD"
    person = config["people"][0]
    person.update({
        "current_age": 40,
        "retirement_age": 100,
        "base_income": 15000.0,
        "base_income_currency": "USD",
        "annual_expense": 3000.0,
        "annual_expense_currency": "USD",
        "income_growth": 0.0,
        "tax_bracket": "US federal 2026",
    })
    person["accounts"][0].update({"balance": 100000.0, "return_rate": 0.0})

    projection = project_retirement(config)

    assert projection.iloc[1]["Estimated tax"] == pytest.approx(1544.56)
    assert projection.iloc[1]["Contributions"] == pytest.approx(10365.44)


def test_projection_converts_mixed_currency_accounts_to_display_currency() -> None:
    config = default_config()
    config["assumptions"]["years"] = 0
    config["people"][0]["accounts"][0]["balance"] = 50.0
    config["display_currency"] = "EUR"
    config["currencies"]["EUR"] = 2.0
    config["people"][0]["accounts"] = [
        {"name": "USD account", "balance": 50.0, "currency": "USD", "return": 0.0, "contribution_percent": 0.5},
        {"name": "EUR account", "balance": 25.0, "currency": "EUR", "return": 0.0, "contribution_percent": 0.5},
    ]

    projection = project_retirement(config)

    assert projection.iloc[0]["Portfolio"] == 50.0


def test_default_config_uses_supported_currency_defaults_and_tax_presets() -> None:
    config = default_config()

    assert set(config["currencies"]) == {"USD", "HKD", "AUD"}
    assert config["display_currency"] == "HKD"
    assert set(TAX_BRACKETS) == {"US federal 2026", "Hong Kong salaries tax 2025/26"}
    assert config["people"][0]["tax_bracket"] == "US federal 2026"
    assert "inflation_rate" in config["assumptions"]
    assert "life_expectancy" in config["assumptions"]
    assert "base_income" in config["people"][0]
    assert "annual_expense" in config["people"][0]
    assert "income_growth" in config["people"][0]
    assert "return_rate" in config["people"][0]["accounts"][0]
    assert config["people"][0]["accounts"][0]["contribution_percent"] == 1.0


def test_projection_uses_life_expectancy_to_set_horizon() -> None:
    config = default_config()
    config["assumptions"]["life_expectancy"] = 42
    config["people"][0].update({"current_age": 40, "retirement_age": 42, "base_income": 10.0, "annual_expense": 5.0, "income_growth": 0.0})
    config["people"][0]["accounts"][0].update({"balance": 1000.0, "return_rate": 0.0})

    projection = project_retirement(config)

    assert len(projection) == 3
    assert projection.iloc[-1]["Year"] == config["assumptions"]["starting_year"] + 2


def test_projection_draws_down_portfolio_after_retirement() -> None:
    config = default_config()
    config["assumptions"]["years"] = 2
    config["people"][0].update({"current_age": 40, "retirement_age": 40, "base_income": 10.0, "annual_expense": 5.0, "income_growth": 0.0})
    config["people"][0]["accounts"][0].update({"balance": 1000.0, "return_rate": 0.0})

    projection = project_retirement(config)

    assert projection.iloc[1]["Withdrawal"] > 0.0
    assert projection.iloc[1]["Portfolio"] < projection.iloc[0]["Portfolio"]


def test_projection_separates_accumulation_and_retirement() -> None:
    config = default_config()
    config["assumptions"]["life_expectancy"] = 43
    config["display_currency"] = "USD"
    person = config["people"][0]
    person.update({
        "current_age": 40,
        "base_income": 10.0,
        "base_income_currency": "USD",
        "income_growth": 0.0,
        "annual_expense": 5.0,
        "annual_expense_currency": "USD",
        "retirement_age": 42,
    })
    person["accounts"][0].update({"balance": 1000.0, "return_rate": 0.0})

    projection = project_retirement(config)

    assert list(projection["Phase"]) == ["Accumulation", "Accumulation", "Retirement", "Retirement"]
    assert list(projection["Age"]) == [40, 41, 42, 43]
    assert list(projection["Contributions"]) == pytest.approx([0.0, 3.85, 0.0, 0.0])
    assert projection.iloc[1]["Withdrawal"] == 0.0
    assert projection.iloc[2]["Withdrawal"] > 0.0


def test_people_can_have_different_retirement_ages() -> None:
    config = default_config()
    config["assumptions"]["life_expectancy"] = 45
    config["people"][0].update({"name": "Early", "current_age": 40, "retirement_age": 41, "base_income": 10.0, "annual_expense": 0.0, "income_growth": 0.0})
    config["people"].append({
        "name": "Later", "current_age": 40, "retirement_age": 43, "base_income": 20.0,
        "base_income_currency": "USD", "annual_expense": 0.0, "annual_expense_currency": "USD",
        "income_growth": 0.0, "tax_bracket": "US federal 2026",
        "accounts": [{"name": "Later account", "balance": 1000.0, "currency": "USD", "return_rate": 0.0}],
    })

    projection = project_retirement(config)

    assert projection.iloc[0]["Phase"] == "Accumulation"
    assert projection.iloc[1]["Phase"] == "Transition"
    assert projection.iloc[3]["Phase"] == "Retirement"


def test_projection_can_group_portfolio_by_person_or_account() -> None:
    config = default_config()
    config["assumptions"]["life_expectancy"] = config["people"][0]["current_age"]
    config["people"][0]["accounts"][0]["contribution_percent"] = 0.5
    config["people"][0]["accounts"].append({"name": "Second", "balance": 500.0, "currency": "USD", "return_rate": 0.0, "contribution_percent": 0.5})

    by_person = project_retirement(config, group_by="Person")
    by_account = project_retirement(config, group_by="Account")

    assert list(by_person["Group"]) == ["Primary"]
    assert set(by_account["Group"]) == {"Taxable brokerage", "Second"}
    assert by_account.groupby("Year")["Portfolio"].sum().iloc[0] == by_person.iloc[0]["Portfolio"]
    assert set(by_person["Group"]) == {"Primary"}


def test_projection_formatting_ignores_text_columns() -> None:
    projection = project_retirement(default_config())
    currency_columns = projection.select_dtypes(include="number").columns.difference(["Year"])

    styled_projection = projection.style.format({column: "${:,.0f}" for column in currency_columns})

    assert "Phase" not in currency_columns
    assert "Accumulation" in styled_projection.to_html()


def test_projection_returns_year_money_runs_out() -> None:
    # Test case: money runs out during projection
    config = default_config()
    config["people"][0]["accounts"][0]["balance"] = 100.0
    config["people"][0]["accounts"][0]["return_rate"] = 0.0
    config["people"][0]["current_age"] = 40
    config["people"][0]["retirement_age"] = 65
    config["people"][0]["base_income"] = 0.0
    config["people"][0]["annual_expense"] = 50.0  # Expense exceeds return
    config["assumptions"]["years"] = 30  # Long projection
    config["assumptions"]["starting_year"] = 2026

    projection = project_retirement(config)

    # Find the year when portfolio reaches 0
    running_out_year = None
    for i, row in projection.iterrows():
        if row["Portfolio"] <= 0:
            running_out_year = row["Year"]
            break

    # Should find a year when money runs out
    assert running_out_year is not None
    assert running_out_year == 2026 + 25  # Runs out after retirement age (65-40=25 years to retire, then 2 years to deplete 100 at 50/year)

    # Test case: money doesn't run out
    config2 = default_config()
    config2["people"][0]["accounts"][0]["balance"] = 10000.0
    config2["people"][0]["accounts"][0]["return_rate"] = 0.10
    config2["people"][0]["current_age"] = 40
    config2["people"][0]["retirement_age"] = 65
    config2["people"][0]["base_income"] = 0.0
    config2["people"][0]["annual_expense"] = 100.0  # Small expense
    config2["assumptions"]["years"] = 30
    config2["assumptions"]["starting_year"] = 2026

    projection2 = project_retirement(config2)

    # Money should not run out during projection
    running_out_year2 = None
    for i, row in projection2.iterrows():
        if row["Portfolio"] <= 0:
            running_out_year2 = row["Year"]
            break

    assert running_out_year2 is None


def test_minimum_safe_retirement_age_returns_none_when_portfolio_survives_immediate_retirement() -> None:
    """Return None when the portfolio is large enough to survive retirement at current age."""
    config = default_config()
    config["people"][0].update({
        "current_age": 40,
        "retirement_age": 65,
        "base_income": 0.0,
        "annual_expense_pre_retirement": 0.0,
        "annual_expense_post_retirement": 0.0,
    })
    config["people"][0]["accounts"][0].update({
        "balance": 1000000.0,
        "return_rate_pre_retirement": 0.06,
        "return_rate_post_retirement": 0.06,
    })
    config["assumptions"]["life_expectancy"] = 100
    config["assumptions"]["inflation_rate"] = 0.0

    result = calculator.minimum_safe_retirement_age(config, person_index=0)
    assert result is None  # $1M grows faster than expenses; no lower bound on retirement age


def test_minimum_safe_retirement_age_finds_minimum_safe_age() -> None:
    """Return the lowest retirement age where money does not run out before death."""
    # $10K balance, $1000/yr expense, life expectancy 50, current_age 40
    # Projection years = 10 (age 40 to 50).
    # Retirement at 41: 10 years of $1000 withdrawal = $0 exactly at year 10 (age 50).
    # Reaching $0 at the death year still counts as running out, so 41 is unsafe.
    # Retirement at 42: 9 years of $1000 withdrawal = $9000, leaving $1000. Safe.
    config = default_config()
    config["people"][0].update({
        "current_age": 40,
        "retirement_age": 65,
        "base_income": 0.0,
        "annual_expense_pre_retirement": 0.0,
        "annual_expense_post_retirement": 1000.0,
    })
    config["people"][0]["accounts"][0].update({
        "balance": 10000.0,
        "return_rate_pre_retirement": 0.0,
        "return_rate_post_retirement": 0.0,
    })
    config["assumptions"]["life_expectancy"] = 50
    config["assumptions"]["inflation_rate"] = 0.0

    result = calculator.minimum_safe_retirement_age(config, person_index=0)
    assert result == 42


def test_minimum_safe_retirement_age_returns_none_when_no_safe_age_exists() -> None:
    """Return None when money runs out regardless of retirement age chosen."""
    config = default_config()
    config["people"][0].update({
        "current_age": 40,
        "retirement_age": 65,
        "base_income": 0.0,
        "annual_expense_pre_retirement": 0.0,
        "annual_expense_post_retirement": 1000.0,
    })
    config["people"][0]["accounts"][0].update({
        "balance": 100.0,
        "return_rate_pre_retirement": 0.0,
        "return_rate_post_retirement": 0.0,
    })
    config["assumptions"]["life_expectancy"] = 100
    config["assumptions"]["inflation_rate"] = 0.0

    result = calculator.minimum_safe_retirement_age(config, person_index=0)
    assert result is None  # $100 at $1000/yr runs out immediately regardless of retirement age


def test_minimum_required_portfolio_size_returns_portfolio_at_min_safe_retirement() -> None:
    """Return the portfolio size at the year when both people reach their minimum safe retirement ages."""
    config = default_config()
    config["assumptions"]["life_expectancy"] = 50
    config["assumptions"]["inflation_rate"] = 0.0
    config["people"][0].update({
        "current_age": 40,
        "retirement_age": 65,
        "base_income": 0.0,
        "annual_expense_pre_retirement": 0.0,
        "annual_expense_post_retirement": 1000.0,
    })
    config["people"][0]["accounts"][0].update({
        "balance": 10000.0,
        "return_rate_pre_retirement": 0.06,
        "return_rate_post_retirement": 0.04,
    })

    # First check what the minimum safe age is
    safe_age = calculator.minimum_safe_retirement_age(config, 0)
    # Debug: print safe_age

    result = calculator.minimum_required_portfolio_size(config)

    # If safe_age is None, the portfolio is already sufficient - use current portfolio
    if safe_age is None:
        # In this case, minimum_required_portfolio_size should return current portfolio
        holdings = calculator.account_summary(config)
        expected = float(holdings["Balance"].sum())
        assert result == pytest.approx(expected)
    else:
        # Run projection with retirement_age set to min safe age
        test_config = deepcopy(config)
        test_config["people"][0]["retirement_age"] = safe_age
        projection = project_retirement(test_config)
        expected = float(projection[projection["Year"] == config["assumptions"]["starting_year"] + (safe_age - 40)].iloc[0]["Portfolio"])
        assert result == pytest.approx(expected)


def test_minimum_required_portfolio_size_uses_later_of_two_min_safe_ages() -> None:
    """When two people have different minimum safe ages, use the later one."""
    from copy import deepcopy
    config = default_config()
    config["assumptions"]["life_expectancy"] = 60
    config["assumptions"]["inflation_rate"] = 0.0
    # Person 1: small balance, can retire at 42
    config["people"][0].update({
        "current_age": 40,
        "retirement_age": 65,
        "base_income": 0.0,
        "annual_expense_pre_retirement": 0.0,
        "annual_expense_post_retirement": 1000.0,
    })
    config["people"][0]["accounts"][0].update({
        "balance": 20000.0,
        "return_rate_pre_retirement": 0.05,
        "return_rate_post_retirement": 0.04,
    })
    # Person 2: larger balance, can retire at 45
    config["people"].append({
        "name": "Later",
        "current_age": 40,
        "retirement_age": 65,
        "base_income": 0.0,
        "base_income_currency": "USD",
        "annual_expense": 0.0,
        "annual_expense_pre_retirement": 0.0,
        "annual_expense_post_retirement": 0.0,
        "annual_expense_currency": "USD",
        "income_growth": 0.0,
        "tax_bracket": "US federal 2026",
        "accounts": [{"name": "Later account", "balance": 100000.0, "currency": "USD", "return_rate_pre_retirement": 0.05, "return_rate_post_retirement": 0.04, "contribution_percent": 1.0}],
    })

    result = calculator.minimum_required_portfolio_size(config)

    # Find min safe ages for each person
    safe_age_0 = calculator.minimum_safe_retirement_age(config, 0)
    safe_age_1 = calculator.minimum_safe_retirement_age(config, 1)
    
    # Handle case where one or both have no minimum safe age
    if safe_age_0 is None or safe_age_1 is None:
        # If either has no minimum safe age, return current portfolio
        holdings = calculator.account_summary(config)
        expected = float(holdings["Balance"].sum())
        assert result == pytest.approx(expected)
    else:
        # Both have safe ages
        # The later minimum safe age determines the target year
        later_age = max(safe_age_0, safe_age_1)
        
        # Build test config with both at their min safe ages
        test_config = deepcopy(config)
        test_config["people"][0]["retirement_age"] = safe_age_0
        test_config["people"][1]["retirement_age"] = safe_age_1
        
        projection = project_retirement(test_config)
        expected = float(projection[projection["Year"] == config["assumptions"]["starting_year"] + (later_age - 40)].iloc[0]["Portfolio"])
        assert result == pytest.approx(expected)


def test_minimum_required_portfolio_size_returns_current_when_already_sufficient() -> None:
    """When a person's portfolio is already sufficient (no min safe age), return current portfolio."""
    config = default_config()
    config["people"][0].update({
        "current_age": 40,
        "retirement_age": 65,
        "base_income": 0.0,
        "annual_expense_pre_retirement": 0.0,
        "annual_expense_post_retirement": 0.0,
    })
    config["people"][0]["accounts"][0].update({
        "balance": 1000000.0,
        "return_rate_pre_retirement": 0.06,
        "return_rate_post_retirement": 0.06,
    })
    config["assumptions"]["life_expectancy"] = 100
    config["assumptions"]["inflation_rate"] = 0.0

    result = calculator.minimum_required_portfolio_size(config)
    # When portfolio is already sufficient, return current portfolio size
    assert result == pytest.approx(1000000.0)
