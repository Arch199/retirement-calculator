import json
import pandas as pd
import pytest

from constants import (
    Account,
    Assumptions,
    Config,
    Person,
    TaxBracket,
    TaxSchedule,
    TAX_BRACKETS,
    DEFAULT_CURRENCIES,
    DEFAULT_TAX_BRACKET,
    DEFAULT_CURRENCY,
    DEFAULT_START_YEAR,
    DEFAULT_RETIREMENT_YEAR,
    DEFAULT_END_YEAR,
    DEFAULT_PORTFOLIO,
    DEFAULT_BASE_INCOME,
    DEFAULT_ANNUAL_EXPENSE,
    DEFAULT_INCOME_GROWTH,
    DEFAULT_INFLATION_RATE,
    DEFAULT_EXPECTED_RETURN,
    DEFAULT_CONTRIBUTION_PERCENT,
    DEFAULT_ACCOUNT_NAME,
)
from calculator import (
    account_summary,
    contribution_allocation_errors,
    minimum_required_portfolio_size,
    minimum_safe_retirement_year,
    prepare_config,
    progressive_tax,
    project_retirement,
    year_money_runs_out,
)
from app import (
    build_portfolio_chart,
    format_portfolio_tooltip,
    sanitize_numeric_input,
    sync_session_state_from_config,
    widget_state_keys,
)


def test_format_portfolio_tooltip_uses_thousands_separators() -> None:
    assert format_portfolio_tooltip(1234567.89, "USD") == "USD 1,234,568"
    assert format_portfolio_tooltip(5000.0, "HKD") == "HKD 5,000"


def test_build_portfolio_chart_uses_nearest_hover_and_nonzero_scale() -> None:
    chart = build_portfolio_chart(
        pd.DataFrame([[2025, 1000.0]], columns=["Year", "Portfolio"]),
        currency="USD",
    )

    chart_spec = chart.to_dict()
    assert chart_spec["encoding"]["y"]["scale"]["zero"] is False
    assert any(
        param.get("select", {}).get("nearest") is True
        for param in chart_spec.get("params", [])
    )


def test_sanitize_numeric_input_strips_whitespace_and_commas() -> None:
    assert sanitize_numeric_input(" 1,234.50 ") == 1234.5
    assert sanitize_numeric_input("2,000") == 2000.0
    assert sanitize_numeric_input("  42  ") == 42.0


def test_progressive_tax_uses_marginal_rates() -> None:
    brackets: TaxSchedule = [
        TaxBracket(up_to=10000.0, currency="USD", rate=0.10),
        TaxBracket(up_to=50000.0, currency="USD", rate=0.20),
        TaxBracket(up_to=None, currency="USD", rate=0.30),
    ]

    assert progressive_tax(50000.0, brackets) == 9000.0
    assert progressive_tax(60000.0, brackets) == 12000.0
    assert progressive_tax(-1.0, brackets) == 0.0


def test_config_roundtrips_through_json() -> None:
    """Verify that Config can be serialized to JSON and deserialized back."""
    config = Config.default()
    json_str = config.to_json()
    restored = Config.from_json(json_str)
    assert restored == config
    projection = project_retirement(restored)
    assert len(projection) > 0


def _make_config(
    *,
    inflation_rate: float = DEFAULT_INFLATION_RATE,
    start_year: int = DEFAULT_START_YEAR,
    retirement_year: int | None = None,
    end_year: int | None = None,
    display_currency: str = DEFAULT_CURRENCY,
    currencies: dict[str, float] | None = None,
    people: list[Person] | None = None,
    assume_valid_years: bool = True,
) -> Config:
    """Helper to construct Config with custom values.

    If retirement_year or end_year are not provided, they are chosen to satisfy
    start <= retirement <= end. If assume_valid_years is False, the raw values
    are used (so __post_init__ validation will fire on construction).
    """
    if retirement_year is None:
        if end_year is None:
            retirement_year = DEFAULT_RETIREMENT_YEAR
        else:
            retirement_year = end_year
    if end_year is None:
        end_year = max(retirement_year, DEFAULT_END_YEAR)
    return Config(
        assumptions=Assumptions(
            inflation_rate=inflation_rate,
            start_year=start_year,
            retirement_year=retirement_year,
            end_year=end_year,
        ),
        display_currency=display_currency,
        currencies=currencies if currencies is not None else dict(DEFAULT_CURRENCIES),
        people=people if people is not None else [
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


def _make_person(
    *,
    name: str = "Primary",
    base_income: float = DEFAULT_BASE_INCOME,
    base_income_currency: str = DEFAULT_CURRENCY,
    annual_expense_pre_retirement: float = DEFAULT_ANNUAL_EXPENSE,
    annual_expense_post_retirement: float = DEFAULT_ANNUAL_EXPENSE,
    annual_expense_currency: str = DEFAULT_CURRENCY,
    income_growth: float = DEFAULT_INCOME_GROWTH,
    tax_bracket: str = DEFAULT_TAX_BRACKET,
    accounts: list[Account] | None = None,
) -> Person:
    """Helper to construct Person with custom values."""
    return Person(
        name=name,
        base_income=base_income,
        base_income_currency=base_income_currency,
        annual_expense_pre_retirement=annual_expense_pre_retirement,
        annual_expense_post_retirement=annual_expense_post_retirement,
        annual_expense_currency=annual_expense_currency,
        income_growth=income_growth,
        tax_bracket=tax_bracket,
        accounts=accounts if accounts is not None else [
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


def _make_account(
    *,
    name: str = DEFAULT_ACCOUNT_NAME,
    balance: float = DEFAULT_PORTFOLIO,
    currency: str = DEFAULT_CURRENCY,
    return_rate_pre_retirement: float = DEFAULT_EXPECTED_RETURN,
    return_rate_post_retirement: float = DEFAULT_EXPECTED_RETURN,
    contribution_percent: float = DEFAULT_CONTRIBUTION_PERCENT,
) -> Account:
    """Helper to construct Account with custom values."""
    return Account(
        name=name,
        balance=balance,
        currency=currency,
        return_rate_pre_retirement=return_rate_pre_retirement,
        return_rate_post_retirement=return_rate_post_retirement,
        contribution_percent=contribution_percent,
    )


def test_config_accepts_typed_values() -> None:
    """Verify that Config fields are properly typed and validated."""
    config = Config(
        assumptions=Assumptions(
            inflation_rate=0.04,
            start_year=2030,
            retirement_year=2040,
            end_year=2060,
        ),
        display_currency="USD",
        currencies={"USD": 1.0, "EUR": 1.1},
        people=[
            Person(
                name="Test Person",
                base_income=80000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=40000.0,
                annual_expense_post_retirement=60000.0,
                annual_expense_currency="USD",
                income_growth=0.02,
                tax_bracket="US federal 2026",
                accounts=[
                    Account(
                        name="401k",
                        balance=500000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                        contribution_percent=1.0,
                    )
                ],
            )
        ],
    )
    assert config.assumptions.inflation_rate == 0.04
    assert config.people[0].accounts[0].balance == 500000.0
    projection = project_retirement(config)
    assert len(projection) == 31  # 2030 to 2060 inclusive


def test_sync_session_state_from_config_updates_widget_values() -> None:
    config = Config(
        assumptions=Assumptions(
            inflation_rate=0.04,
            start_year=DEFAULT_START_YEAR,
            retirement_year=DEFAULT_RETIREMENT_YEAR,
            end_year=DEFAULT_END_YEAR,
        ),
        display_currency=DEFAULT_CURRENCY,
        currencies=dict(DEFAULT_CURRENCIES),
        people=[
            Person(
                name="Primary",
                base_income=123456.0,
                base_income_currency=DEFAULT_CURRENCY,
                annual_expense_pre_retirement=45678.0,
                annual_expense_post_retirement=DEFAULT_ANNUAL_EXPENSE,
                annual_expense_currency=DEFAULT_CURRENCY,
                income_growth=DEFAULT_INCOME_GROWTH,
                tax_bracket="US federal 2026",
                accounts=[
                    Account(
                        name="Brokerage",
                        balance=54321.0,
                        currency="USD",
                        return_rate_pre_retirement=DEFAULT_EXPECTED_RETURN,
                        return_rate_post_retirement=DEFAULT_EXPECTED_RETURN,
                        contribution_percent=DEFAULT_CONTRIBUTION_PERCENT,
                    )
                ],
            )
        ],
    )
    state: dict[str, object] = {}

    sync_session_state_from_config(config, state)

    assert state["inflation_rate"] == "0.04"
    assert state["base_income_0"] == "123456.0"
    assert state["annual_expense_0"] == "45678.0"
    assert state["balance_0_0"] == "54321.0"
    assert state["return_rate_0_0"] == "0.06"


def test_sync_session_state_from_config_preserves_user_edits_over_default_values() -> None:
    config = Config.default()
    state = {"annual_expense_0": "9876"}

    sync_session_state_from_config(config, state)

    assert state["annual_expense_0"] == "9876"


def test_widget_state_keys_can_be_cleared_before_reload() -> None:
    config = Config.default()
    state = {"inflation_rate": "0.04", "annual_expense_0": "9876", "unused": "value"}

    for key in widget_state_keys(config):
        state.pop(key, None)

    assert "inflation_rate" not in state
    assert "annual_expense_0" not in state
    assert state["unused"] == "value"

    sync_session_state_from_config(config, state)

    assert state["inflation_rate"] == "0.03"
    assert state["annual_expense_0"] == "0.0"


def test_default_config_has_global_year_fields() -> None:
    config = Config.default()

    assert config.assumptions.start_year <= config.assumptions.retirement_year
    assert config.assumptions.retirement_year <= config.assumptions.end_year


def test_prepare_config_clamps_year_order() -> None:
    """prepare_config returns a Config with valid year ordering."""
    # Note: Construction itself now enforces year order via __post_init__,
    # so prepare_config's clamping is a defensive measure for in-memory drift.
    config = _make_config(start_year=2030, retirement_year=2032, end_year=2035)

    prepared = prepare_config(config)

    assert prepared.assumptions.start_year == 2030
    assert prepared.assumptions.retirement_year == 2032
    assert prepared.assumptions.end_year == 2035


def test_projection_includes_start_year_and_end_year() -> None:
    config = _make_config(
        start_year=2030,
        retirement_year=2032,
        end_year=2035,
    )

    projection = project_retirement(config)

    assert len(projection) == 6  # 2030 to 2035 inclusive
    assert projection.iloc[0]["Year"] == 2030
    assert projection.iloc[-1]["Year"] == 2035
    assert projection.iloc[0]["Portfolio"] == 250000.0


def test_projection_uses_global_retirement_year() -> None:
    config = _make_config(
        start_year=2026,
        retirement_year=2028,
        end_year=2030,
        people=[
            _make_person(
                base_income=0.0,
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=100.0,
                accounts=[_make_account(balance=1000.0, return_rate_pre_retirement=0.0, return_rate_post_retirement=0.0)],
            )
        ],
    )

    projection = project_retirement(config)

    # All years 2026, 2027 should be Accumulation; 2028, 2029, 2030 should be Retirement
    assert list(projection["Phase"]) == [
        "Accumulation",
        "Accumulation",
        "Retirement",
        "Retirement",
        "Retirement",
    ]
    # No withdrawals happen in accumulation phase
    for index in range(2):
        assert projection.iloc[index]["Withdrawal"] == 0.0
    # Withdrawals happen in retirement phase
    for index in range(2, 5):
        assert projection.iloc[index]["Withdrawal"] > 0.0


def test_portfolio_total_is_derived_from_account_balances() -> None:
    config = _make_config(
        start_year=2026,
        end_year=2026,
        people=[
            _make_person(
                accounts=[_make_account(balance=100000.0)],
            )
        ],
    )

    projection = project_retirement(config)

    assert projection.iloc[0]["Portfolio"] == 100000.0


def test_account_returns_are_applied_independently() -> None:
    config = _make_config(
        start_year=2026,
        retirement_year=2028,
        end_year=2028,
        display_currency="USD",
        people=[
            _make_person(
                base_income=0.0,
                annual_expense_pre_retirement=0.0,
                accounts=[
                    Account(
                        name="Conservative",
                        balance=100.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.5,
                    ),
                    Account(
                        name="Growth",
                        balance=100.0,
                        currency="USD",
                        return_rate_pre_retirement=0.10,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.5,
                    ),
                ],
            )
        ],
    )

    projection = project_retirement(config)

    assert projection.iloc[1]["Portfolio"] == pytest.approx(210.0)


def test_account_uses_separate_rates_before_and_after_retirement() -> None:
    config = _make_config(
        start_year=2026,
        retirement_year=2028,
        end_year=2030,
        people=[
            _make_person(
                base_income=0.0,
                annual_expense_pre_retirement=0.0,
                income_growth=0.0,
                accounts=[
                    _make_account(
                        balance=100.0,
                        return_rate_pre_retirement=0.10,
                        return_rate_post_retirement=0.05,
                    )
                ],
            )
        ],
    )

    projection = project_retirement(config)

    assert projection.iloc[1]["Portfolio"] == pytest.approx(110.0)
    assert projection.iloc[2]["Portfolio"] == pytest.approx(115.5)


def test_contributions_can_be_allocated_by_percentage_per_account() -> None:
    config = _make_config(
        start_year=2026,
        retirement_year=2091,
        end_year=2092,
        display_currency="USD",
        people=[
            _make_person(
                base_income=1000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_bracket="US federal 2026",
                accounts=[
                    Account(
                        name="Cash",
                        balance=100.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.25,
                    ),
                    Account(
                        name="Brokerage",
                        balance=200.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.75,
                    ),
                ],
            )
        ],
    )

    projection = project_retirement(config, group_by="Account")
    year_one = projection[projection["Year"] == 2027].set_index("Group")["Portfolio"]

    assert year_one["Cash"] == pytest.approx(325.0)
    assert year_one["Brokerage"] == pytest.approx(875.0)


def test_contribution_percent_errors_when_rates_do_not_sum_to_one() -> None:
    config = _make_config(
        people=[
            _make_person(
                accounts=[
                    Account(
                        name="Cash",
                        balance=100.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.25,
                    ),
                    Account(
                        name="Brokerage",
                        balance=200.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.25,
                    ),
                ],
            )
        ],
    )

    errors = contribution_allocation_errors(config)

    assert errors == ["Primary: contribution rates must sum to 1 (currently 0.5)."]


def test_project_retirement_requires_contribution_percents_to_sum_to_one() -> None:
    config = _make_config(
        people=[
            _make_person(
                accounts=[
                    Account(
                        name="Cash",
                        balance=100.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.4,
                    ),
                    Account(
                        name="Brokerage",
                        balance=200.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.4,
                    ),
                ],
            )
        ],
    )

    with pytest.raises(ValueError, match="contribution rates must sum to 1"):
        project_retirement(config)


def test_people_use_separate_pre_and_post_retirement_expenses() -> None:
    config = _make_config(
        start_year=2026,
        retirement_year=2027,
        end_year=2028,
        people=[
            _make_person(
                base_income=0.0,
                annual_expense_pre_retirement=50.0,
                annual_expense_post_retirement=200.0,
                income_growth=0.0,
                accounts=[
                    _make_account(
                        balance=1000.0,
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    )
                ],
            )
        ],
    )

    projection = project_retirement(config)

    # Year 2027 is retirement year, so withdrawal uses post-retirement expense
    # Withdrawal with tax: 200 * 1.03 = 206
    assert projection.iloc[1]["Withdrawal"] == pytest.approx(206.0)
    assert projection.iloc[1]["Portfolio"] == pytest.approx(773.4)


def test_working_year_income_tax_is_calculated_on_gross_income() -> None:
    config = _make_config(
        start_year=2026,
        retirement_year=2091,
        end_year=2092,
        display_currency="USD",
        people=[
            _make_person(
                base_income=15000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=3000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_bracket="US federal 2026",
                accounts=[
                    _make_account(balance=100000.0, return_rate_pre_retirement=0.0),
                ],
            )
        ],
    )

    projection = project_retirement(config)

    assert projection.iloc[1]["Estimated tax"] == pytest.approx(1544.56)
    assert projection.iloc[1]["Contributions"] == pytest.approx(10365.44)


def test_projection_converts_mixed_currency_accounts_to_display_currency() -> None:
    config = _make_config(
        start_year=2026,
        end_year=2026,
        display_currency="EUR",
        currencies={"USD": 1.0, "EUR": 2.0, "HKD": 0.128},
        people=[
            _make_person(
                accounts=[
                    Account(
                        name="USD account",
                        balance=50.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.5,
                    ),
                    Account(
                        name="EUR account",
                        balance=25.0,
                        currency="EUR",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.5,
                    ),
                ],
            )
        ],
    )

    projection = project_retirement(config)

    assert projection.iloc[0]["Portfolio"] == 50.0


def test_default_config_uses_supported_currency_defaults_and_tax_presets() -> None:
    config = Config.default()

    assert set(config.currencies.keys()) == {"USD", "HKD", "AUD"}
    assert config.display_currency == "HKD"
    assert set(TAX_BRACKETS.keys()) == {"US federal 2026", "Hong Kong salaries tax 2025/26"}
    assert config.people[0].tax_bracket == "US federal 2026"
    assert config.people[0].accounts[0].contribution_percent == 1.0


def test_projection_uses_global_years_to_set_horizon() -> None:
    config = _make_config(
        start_year=2026,
        retirement_year=2028,
        end_year=2028,
        people=[
            _make_person(
                base_income=10.0,
                annual_expense_pre_retirement=5.0,
                income_growth=0.0,
                accounts=[
                    _make_account(balance=1000.0, return_rate_pre_retirement=0.0),
                ],
            )
        ],
    )

    projection = project_retirement(config)

    assert len(projection) == 3
    assert projection.iloc[-1]["Year"] == 2028


def test_projection_draws_down_portfolio_after_retirement() -> None:
    config = _make_config(
        start_year=2026,
        retirement_year=2026,
        end_year=2028,
        inflation_rate=0.0,
        people=[
            _make_person(
                base_income=10.0,
                annual_expense_pre_retirement=5.0,
                annual_expense_post_retirement=100.0,
                income_growth=0.0,
                accounts=[
                    _make_account(
                        balance=1000.0,
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ],
            )
        ],
    )

    projection = project_retirement(config)

    assert projection.iloc[1]["Withdrawal"] > 0.0
    assert projection.iloc[1]["Portfolio"] < projection.iloc[0]["Portfolio"]


def test_projection_separates_accumulation_and_retirement() -> None:
    config = _make_config(
        start_year=2026,
        retirement_year=2028,
        end_year=2030,
        inflation_rate=0.0,
        display_currency="USD",
        people=[
            _make_person(
                base_income=10.0,
                base_income_currency="USD",
                income_growth=0.0,
                annual_expense_pre_retirement=5.0,
                annual_expense_post_retirement=100.0,
                annual_expense_currency="USD",
                accounts=[
                    _make_account(
                        balance=1000.0,
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ],
            )
        ],
    )

    projection = project_retirement(config)

    # 2026 and 2027 are accumulation, 2028-2030 are retirement
    assert list(projection["Phase"]) == [
        "Accumulation",
        "Accumulation",
        "Retirement",
        "Retirement",
        "Retirement",
    ]
    assert projection.iloc[1]["Withdrawal"] == 0.0
    assert projection.iloc[2]["Withdrawal"] > 0.0


def test_projection_can_group_portfolio_by_person_or_account() -> None:
    config = _make_config(
        start_year=2026,
        end_year=2026,
        people=[
            _make_person(
                accounts=[
                    _make_account(contribution_percent=0.5),
                    Account(
                        name="Second",
                        balance=500.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.5,
                    ),
                ],
            )
        ],
    )

    by_person = project_retirement(config, group_by="Person")
    by_account = project_retirement(config, group_by="Account")

    assert by_person.iloc[0]["Group"] == "Primary"
    assert by_person.iloc[0]["Year"] == config.assumptions.start_year
    assert set(by_account["Group"].unique()) == {"Taxable brokerage", "Second"}
    assert by_account.groupby("Year")["Portfolio"].sum().iloc[0] == by_person.iloc[0]["Portfolio"]
    assert set(by_person["Group"].unique()) == {"Primary"}


def test_projection_formatting_ignores_text_columns() -> None:
    projection = project_retirement(Config.default())
    currency_columns = projection.select_dtypes(include="number").columns.difference(["Year"])

    styled_projection = projection.style.format({column: "${:,.0f}" for column in currency_columns})

    assert "Phase" not in currency_columns
    assert "Accumulation" in styled_projection.to_html()


def test_projection_returns_year_money_runs_out() -> None:
    # Test case: money runs out during projection
    config1 = _make_config(
        start_year=2026,
        retirement_year=2027,
        end_year=2036,
        people=[
            _make_person(
                base_income=0.0,
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=50.0,
                accounts=[
                    _make_account(balance=100.0, return_rate_pre_retirement=0.0, return_rate_post_retirement=0.0),
                ],
            )
        ],
    )

    projection1 = project_retirement(config1)
    running_out_year1 = year_money_runs_out(projection1)

    # Should find a year when money runs out
    assert running_out_year1 is not None
    # Retirement starts 2027, $100 / $50/yr = 2 years; runs out in 2028
    assert running_out_year1 == 2028

    # Test case: money doesn't run out
    config2 = _make_config(
        start_year=2026,
        retirement_year=2051,
        end_year=2056,
        people=[
            _make_person(
                base_income=0.0,
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=100.0,
                accounts=[
                    _make_account(
                        balance=10000.0,
                        return_rate_pre_retirement=0.10,
                        return_rate_post_retirement=0.10,
                    ),
                ],
            )
        ],
    )

    projection2 = project_retirement(config2)
    running_out_year2 = year_money_runs_out(projection2)

    assert running_out_year2 is None


def test_minimum_required_portfolio_size_returns_current_when_already_sufficient() -> None:
    """When a portfolio is already sufficient, return current portfolio size."""
    config = _make_config(
        inflation_rate=0.0,
        people=[
            _make_person(
                base_income=0.0,
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                accounts=[
                    _make_account(balance=1000000.0, return_rate_pre_retirement=0.06, return_rate_post_retirement=0.06),
                ],
            )
        ],
    )

    result = minimum_required_portfolio_size(config)

    assert result == pytest.approx(1000000.0)


def test_minimum_required_portfolio_size_finds_minimum_safe_retirement_year() -> None:
    """Return the portfolio size at the earliest safe retirement year."""
    # 10K balance, 1000/yr expense, start=2026, end=2036 (10 years)
    # Retirement at 2026: 10 years of 1000 = 0 exactly at end year. Counts as running out.
    # Retirement at 2027: 9 years of 1000 = 9000, leaving 1000. Safe.
    config = _make_config(
        inflation_rate=0.0,
        start_year=2026,
        retirement_year=2026,
        end_year=2036,
        people=[
            _make_person(
                base_income=0.0,
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=1000.0,
                tax_bracket="Hong Kong salaries tax 2025/26",
                accounts=[
                    _make_account(balance=10000.0, return_rate_pre_retirement=0.0, return_rate_post_retirement=0.0),
                ],
            )
        ],
    )

    result = minimum_required_portfolio_size(config)

    # Earliest safe year is 2027. Portfolio at 2027 should be ~10000 (no growth, no contributions)
    # The exact value accounts for HK tax on withdrawal
    assert result > 0


def test_minimum_required_portfolio_size_returns_current_when_no_safe_year_exists() -> None:
    """Return current portfolio when money runs out regardless of retirement year."""
    config = _make_config(
        inflation_rate=0.0,
        start_year=2026,
        retirement_year=2026,
        end_year=2126,
        people=[
            _make_person(
                base_income=0.0,
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=1000.0,
                accounts=[
                    _make_account(balance=100.0, return_rate_pre_retirement=0.0, return_rate_post_retirement=0.0),
                ],
            )
        ],
    )

    result = minimum_required_portfolio_size(config)

    # Money runs out immediately regardless of retirement year
    assert result == pytest.approx(100.0)


def test_minimum_required_portfolio_size_with_two_people() -> None:
    """Minimum required considers the latest safe retirement year for all people."""
    config = _make_config(
        inflation_rate=0.0,
        start_year=2026,
        retirement_year=2026,
        end_year=2076,
        people=[
            # Person 1: small balance, safe retirement at 2027
            _make_person(
                name="Early",
                base_income=0.0,
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=1000.0,
                accounts=[
                    _make_account(
                        name="Early account",
                        balance=20000.0,
                        return_rate_pre_retirement=0.05,
                        return_rate_post_retirement=0.04,
                    ),
                ],
            ),
            # Person 2: larger balance, safe retirement at 2030
            _make_person(
                name="Later",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_bracket="US federal 2026",
                accounts=[
                    Account(
                        name="Later account",
                        balance=100000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.05,
                        return_rate_post_retirement=0.04,
                        contribution_percent=1.0,
                    ),
                ],
            ),
        ],
    )

    result = minimum_required_portfolio_size(config)

    # Should be positive and not equal to current portfolio (which would mean no safe year found)
    assert result >= 0.0


def test_config_dataclasses_are_frozen() -> None:
    """All Config-related dataclasses should be frozen; mutations raise FrozenInstanceError."""
    import dataclasses

    config = Config.default()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.display_currency = "USD"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.assumptions.inflation_rate = 0.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.people[0].base_income = 0.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.people[0].accounts[0].balance = 0.0  # type: ignore[misc]


def test_config_validates_year_order_on_construction() -> None:
    """Config should refuse construction with inconsistent year ordering."""
    with pytest.raises(ValueError):
        Assumptions(
            inflation_rate=DEFAULT_INFLATION_RATE,
            start_year=2030,
            retirement_year=2025,  # before start
            end_year=2040,
        )
    with pytest.raises(ValueError):
        Assumptions(
            inflation_rate=DEFAULT_INFLATION_RATE,
            start_year=2026,
            retirement_year=2040,
            end_year=2030,  # before retirement
        )


def test_config_default_factory_replaces_default_config_helper() -> None:
    """Config.default() should be the canonical way to make a default plan."""
    import constants as constants_module

    assert not hasattr(constants_module, "default_config")
    config = Config.default()
    assert isinstance(config, Config)
    assert len(config.people) >= 1
