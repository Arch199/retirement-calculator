from __future__ import annotations

from dataclasses import replace
import time

import pytest

import calculator
import constants
import models


def _make_plan(
    *,
    start_year: int = 2026,
    retirement_year: int = 2030,
    end_year: int = 2035,
    inflation_rate: float = 0.0,
    display_currency: str = "USD",
    display_units: models.DisplayUnits = models.DisplayUnits.REAL,
    currencies: dict[str, float] | None = None,
    people: tuple[models.Person, ...] | None = None,
) -> models.RetirementPlan:
    if currencies is None:
        currencies = {"USD": 1.0, "HKD": 0.128, "AUD": 0.66}
    if people is None:
        people = (
            models.Person(
                id="p1",
                name="Primary",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=100_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=1.0,
                    ),
                ),
            ),
        )
    return models.RetirementPlan(
        assumptions=models.Assumptions(
            inflation_rate=inflation_rate,
            start_year=start_year,
            retirement_year=retirement_year,
            end_year=end_year,
        ),
        display_currency=display_currency,
        display_units=display_units,
        currencies=currencies,
        people=people,
    )


def test_start_year_is_simulated_including_immediate_retirement() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2028,
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=12_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=100_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )

    res = calculator.project_retirement(plan)
    df = res.to_dataframe(models.DisplayUnits.NOMINAL)

    assert list(df["Year"]) == [2026, 2027, 2028]
    assert list(df["Phase"]) == ["Retirement", "Retirement", "Retirement"]
    assert df.iloc[0]["Gross withdrawal"] == pytest.approx(12_000.0)
    assert df.iloc[0]["Portfolio"] == pytest.approx(88_000.0)
    assert df.iloc[-1]["Portfolio"] == pytest.approx(64_000.0)


def test_accumulation_contributions_arrive_at_end_of_year() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2030,
        end_year=2030,
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=1_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,  # 0 tax under allowance
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=1_000.0,
                        cost_basis=1_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.10,
                        return_rate_post_retirement=0.10,
                    ),
                ),
            ),
        ),
    )

    res = calculator.project_retirement(plan)
    df = res.to_dataframe(models.DisplayUnits.NOMINAL)

    # Year 2026: 1000 * 1.10 + 1000 = 2100 (NOT 2200)
    assert df.iloc[0]["Portfolio"] == pytest.approx(2_100.0)
    # Year 2027: 2100 * 1.10 + 1000 = 3310
    assert df.iloc[1]["Portfolio"] == pytest.approx(3_310.0)


def test_monthly_retirement_withdrawals_and_geometric_returns() -> None:
    # Check zero-withdrawal geometric compounding over 12 months matches annual rate
    plan_zero = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2026,
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=1_000.0,
                        cost_basis=1_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.12,
                        return_rate_post_retirement=0.12,
                    ),
                ),
            ),
        ),
    )
    res_zero = calculator.project_retirement(plan_zero)
    assert res_zero.yearly_results[0].portfolio == pytest.approx(1_120.0)

    # Check start-of-month withdrawal recurrence with 12% nominal annual return
    plan_wd = replace(
        plan_zero,
        people=(
            replace(plan_zero.people[0], annual_expense_post_retirement=120.0),
        ),
    )
    res_wd = calculator.project_retirement(plan_wd)
    r_m = (1.12 ** (1.0 / 12.0)) - 1.0
    expected = 1_000.0
    for _ in range(12):
        expected = (expected - 10.0) * (1.0 + r_m)
    assert res_wd.yearly_results[0].portfolio == pytest.approx(expected)


def test_cost_basis_tracking_and_us_ltcg_gross_up_vs_hk_zero_cgt() -> None:
    # Account has 200,000 balance and 100,000 cost basis -> 50% gain ratio
    # US Single retiree spends 80,000/yr:
    # In first year, 50% of gross withdrawal W is capital gain G = 0.5*W.
    # Tax = 0 if G <= 65,550 -> W = 80,000 has G = 40,000 -> 0 tax.
    # If retiree spends 200,000/yr: G > 65,550, 15% LTCG bracket applies above 65,550 gain!
    # Check exact gross-up: G = 0.5*W, Tax = 0.15 * (0.5*W - 65,550), W - Tax = 200,000
    # 0.925 * W + 9,832.50 = 200,000 -> W = 190,167.50 / 0.925 = 205,586.486486...
    us_plan = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2026,
        people=(
            models.Person(
                id="p1",
                name="US Retiree",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=200_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=400_000.0,
                        cost_basis=200_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )

    us_res = calculator.project_retirement(us_plan)
    yr = us_res.yearly_results[0]
    expected_w = (200_000.0 - 0.15 * 65_550.0) / (1.0 - 0.5 * 0.15)
    assert yr.gross_withdrawal == pytest.approx(expected_w, rel=1e-7)
    assert yr.capital_gains_tax == pytest.approx(expected_w - 200_000.0, rel=1e-7)
    assert yr.income_tax == 0.0
    assert yr.portfolio == pytest.approx(400_000.0 - expected_w, rel=1e-7)

    # Same setup under Hong Kong: 0% capital gains tax -> gross == 200,000
    hk_plan = replace(
        us_plan,
        people=(replace(us_plan.people[0], tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26),),
    )
    hk_res = calculator.project_retirement(hk_plan)
    assert hk_res.yearly_results[0].capital_gains_tax == 0.0
    assert hk_res.yearly_results[0].gross_withdrawal == pytest.approx(200_000.0)


def test_unrealized_loss_produces_zero_capital_gains_tax() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2026,
        people=(
            models.Person(
                id="p1",
                name="Loss",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=100_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=200_000.0,
                        cost_basis=300_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )

    res = calculator.project_retirement(plan)
    assert res.yearly_results[0].capital_gains_tax == 0.0
    assert res.yearly_results[0].gross_withdrawal == pytest.approx(100_000.0)


def test_pre_retirement_deficit_draws_from_portfolio_and_tracks_shortfall() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2030,
        end_year=2030,
        people=(
            models.Person(
                id="p1",
                name="Sabbatical",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=60_000.0,
                annual_expense_post_retirement=60_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=100_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )

    res = calculator.project_retirement(plan)
    # 2026: draws 60k -> balance 40k, shortfall 0
    assert res.yearly_results[0].gross_withdrawal == pytest.approx(60_000.0)
    assert res.yearly_results[0].portfolio == pytest.approx(40_000.0)
    assert res.yearly_results[0].shortfall == 0.0
    # 2027: needs 60k, only 40k available -> draws 40k, shortfall 20k -> runs out 2027
    assert res.yearly_results[1].gross_withdrawal == pytest.approx(40_000.0)
    assert res.yearly_results[1].portfolio == 0.0
    assert res.yearly_results[1].shortfall == pytest.approx(20_000.0)
    assert res.year_money_runs_out == 2027


def test_household_pre_retirement_pooling_and_post_retirement_spillover() -> None:
    # Pre-retirement: P1 surplus +50k covers P2 deficit -10k -> net +40k contributed to P1
    # Retirement: P1 (US) has 60k, P2 (HK) has 300k; P1 spends 120k/yr (needs 10k/mo)
    # P1 exhausts own 60k in 6 months (no US tax since 0 gain), then spills over to P2's HK account.
    plan = _make_plan(
        start_year=2026,
        retirement_year=2027,
        end_year=2027,
        people=(
            models.Person(
                id="p1",
                name="Earner",
                base_income=50_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=120_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Earner Account",
                        balance=20_000.0,
                        cost_basis=20_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
            models.Person(
                id="p2",
                name="Spouse",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=10_000.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a2",
                        name="Spouse Account",
                        balance=300_000.0,
                        cost_basis=300_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )

    res = calculator.project_retirement(plan)
    # 2026 (Accumulation): P1 +50k (0 tax under HK allowance via USD->HKD rate ~390k HKD -> wait!
    # 50k USD = 390,625 HKD > 132,000 allowance! Let's check: use US regime for exact or check income_tax!)
    yr0 = res.yearly_results[0]
    assert yr0.gross_withdrawal == 0.0
    assert yr0.contributions == pytest.approx(50_000.0 - yr0.income_tax - 10_000.0)
    # 2027 (Retirement): P1 had 20k + yr0.contributions < 120k, so P1 empties and spills over to P2
    yr1 = res.yearly_results[1]
    assert yr1.balances_by_person["Earner"] == 0.0
    assert yr1.balances_by_person["Spouse"] < 300_000.0
    assert yr1.shortfall == 0.0
    assert res.year_money_runs_out is None


def test_starting_at_zero_and_die_with_zero_are_not_flagged_as_running_out() -> None:
    zero_start = _make_plan(
        start_year=2026,
        retirement_year=2028,
        end_year=2029,
        people=(
            models.Person(
                id="p1",
                name="Starter",
                base_income=10_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=5_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,  # under $16,100 std deduction -> 0 tax
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=0.0,
                        cost_basis=0.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )
    res_zero = calculator.project_retirement(zero_start)
    assert res_zero.year_money_runs_out is None
    assert res_zero.yearly_results[0].portfolio == pytest.approx(10_000.0)

    die_with_zero = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2035,  # 10 years
        people=(
            models.Person(
                id="p1",
                name="Exact",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=100.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=1_000.0,
                        cost_basis=1_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )
    res_exact = calculator.project_retirement(die_with_zero)
    assert res_exact.year_money_runs_out is None
    assert res_exact.yearly_results[-1].portfolio == pytest.approx(0.0, abs=1e-9)


def test_duplicate_names_and_zero_account_person_do_not_corrupt_results() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2030,
        end_year=2030,
        people=(
            models.Person(
                id="p1",
                name="Alex",
                base_income=10_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=1_000.0,
                        cost_basis=1_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
            models.Person(
                id="p2",
                name="Alex",  # duplicate person name, zero accounts!
                base_income=10_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(),
            ),
        ),
    )

    res = calculator.project_retirement(plan)
    # Only p1 has an account; p2's surplus cannot create phantom contributions
    assert res.yearly_results[0].contributions == pytest.approx(10_000.0)
    assert res.yearly_results[0].portfolio == pytest.approx(11_000.0)

    df_by_person = res.to_dataframe(models.DisplayUnits.NOMINAL, group_by="Person")
    assert df_by_person["Group"].nunique() == 2


def test_real_vs_nominal_display_deflation_is_exact() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2028,
        end_year=2030,
        inflation_rate=0.05,
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=10_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=5_000.0,
                annual_expense_post_retirement=10_000.0,
                annual_expense_currency="USD",
                income_growth=0.05,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Zero Real Growth",
                        balance=100_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.05,
                        return_rate_post_retirement=0.05,
                    ),
                ),
            ),
        ),
    )
    # Also test pure 0-cashflow constant real balance
    pure_plan = replace(
        plan,
        people=(
            replace(
                plan.people[0],
                base_income=0.0,
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
            ),
        ),
    )
    pure_res = calculator.project_retirement(pure_plan)
    real_df = pure_res.to_dataframe(models.DisplayUnits.REAL)
    nom_df = pure_res.to_dataframe(models.DisplayUnits.NOMINAL)

    for idx, val in enumerate(real_df["Portfolio"]):
        assert val == pytest.approx(100_000.0)
        assert nom_df.iloc[idx]["Portfolio"] == pytest.approx(100_000.0 * (1.05 ** (idx + 1)))

    # Real expenses match constant 5000 pre-ret and 10000 post-ret
    res = calculator.project_retirement(plan)
    df_real = res.to_dataframe(models.DisplayUnits.REAL)
    df_nom = res.to_dataframe(models.DisplayUnits.NOMINAL)
    assert df_real.iloc[0]["Expenses"] == pytest.approx(5_000.0)
    assert df_real.iloc[1]["Expenses"] == pytest.approx(5_000.0)
    assert df_real.iloc[2]["Expenses"] == pytest.approx(10_000.0)
    assert df_nom.iloc[2]["Expenses"] == pytest.approx(10_000.0 * (1.05 ** 2))


def test_minimum_required_portfolio_at_retirement_is_independent_of_overfunding_or_underfunding() -> None:
    underfunded = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2035,  # 10 years
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=100_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=100.0,
                        cost_basis=100.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )
    overfunded = replace(
        underfunded,
        people=(
            replace(
                underfunded.people[0],
                accounts=(replace(underfunded.people[0].accounts[0], balance=50_000_000.0, cost_basis=50_000_000.0),),
            ),
        ),
    )

    req_under = calculator.minimum_required_portfolio_at_retirement(underfunded)
    req_over = calculator.minimum_required_portfolio_at_retirement(overfunded)

    assert req_under == pytest.approx(1_000_000.0, rel=1e-6)
    assert req_over == pytest.approx(1_000_000.0, rel=1e-6)


def test_minimum_required_portfolio_real_vs_nominal_and_us_ltcg() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2036,
        end_year=2045,  # 10 years
        inflation_rate=0.03,
        people=(
            models.Person(
                id="p1",
                name="US Retiree",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=200_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=5_000_000.0,
                        cost_basis=2_500_000.0,  # 50% gain
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )

    req_real = calculator.minimum_required_portfolio_at_retirement(plan, models.DisplayUnits.REAL)
    req_nom = calculator.minimum_required_portfolio_at_retirement(plan, models.DisplayUnits.NOMINAL)

    assert req_real is not None and req_nom is not None
    assert req_nom == pytest.approx(req_real * (1.03 ** 10), rel=1e-6)
    # Needs > 2M real because of 15% LTCG tax + 3% inflation with 0% nominal return
    assert req_real > 2_000_000.0


def test_minimum_safe_retirement_year_works_from_zero_balance() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2035,
        people=(
            models.Person(
                id="p1",
                name="Saver",
                base_income=100_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=100_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=0.0,
                        cost_basis=0.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )

    safe_year = calculator.minimum_safe_retirement_year(plan)
    assert safe_year is not None
    assert 2027 <= safe_year <= 2035

    # Confirm safe_year survives while safe_year - 1 runs out
    assert calculator.project_retirement(
        replace(plan, assumptions=replace(plan.assumptions, retirement_year=safe_year))
    ).year_money_runs_out is None
    assert calculator.project_retirement(
        replace(plan, assumptions=replace(plan.assumptions, retirement_year=safe_year - 1))
    ).year_money_runs_out is not None


def test_account_summary_separates_native_and_display_currencies() -> None:
    plan = _make_plan(
        display_currency="HKD",
        currencies={"USD": 1.0, "HKD": 0.125, "AUD": 0.66},
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=0.0,
                base_income_currency="HKD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="HKD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="US Brokerage",
                        balance=10_000.0,
                        cost_basis=6_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                    ),
                ),
            ),
        ),
    )

    summary = calculator.account_summary(plan)
    assert len(summary) == 1
    row = summary[0]
    assert row.native_balance == 10_000.0
    assert row.native_cost_basis == 6_000.0
    assert row.currency == "USD"
    assert row.balance_display == pytest.approx(80_000.0)  # 10,000 USD / 0.125
    assert row.unrealized_gain_display == pytest.approx(32_000.0)  # 4,000 USD / 0.125


def test_mixed_currency_projection_converts_to_display_currency() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2027,
        end_year=2027,
        display_currency="EUR",
        currencies={"USD": 1.0, "HKD": 0.125, "EUR": 2.0},
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="USD",
                        balance=50.0,
                        cost_basis=50.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.5,
                    ),
                    models.Account(
                        id="a2",
                        name="EUR",
                        balance=25.0,
                        cost_basis=25.0,
                        currency="EUR",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                        contribution_percent=0.5,
                    ),
                ),
            ),
        ),
    )

    res = calculator.project_retirement(plan)
    # 50 USD + 25*2=50 USD = 100 USD -> 50 EUR
    assert res.yearly_results[0].portfolio == pytest.approx(50.0)


def test_minimum_required_portfolio_zero_expenses_and_zero_accounts() -> None:
    zero_exp = _make_plan()
    assert calculator.minimum_required_portfolio_at_retirement(zero_exp) == 0.0

    no_accounts = _make_plan(
        people=(
            models.Person(
                id="p1",
                name="NoAccounts",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=10_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(),
            ),
        ),
    )
    assert calculator.minimum_required_portfolio_at_retirement(no_accounts) is None


def test_tax_optimal_withdrawal_harvests_us_zero_bracket_then_hk_and_only_affects_retirement() -> None:
    per_person_plan = _make_plan(
        start_year=2026,
        retirement_year=2027,
        end_year=2027,
        people=(
            models.Person(
                id="p1",
                name="US Person",
                base_income=100_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=40_000.0,
                annual_expense_post_retirement=200_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="US Brokerage",
                        balance=500_000.0,
                        cost_basis=250_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
            models.Person(
                id="p2",
                name="HK Person",
                base_income=100_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=40_000.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a2",
                        name="HK Brokerage",
                        balance=500_000.0,
                        cost_basis=250_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )
    tax_opt_plan = replace(
        per_person_plan,
        retirement_withdrawal_strategy=models.RetirementWithdrawalStrategy.TAX_OPTIMAL,
    )

    res_pp = calculator.project_retirement(per_person_plan)
    res_opt = calculator.project_retirement(tax_opt_plan)

    # Pre-retirement year (2026) MUST be 100% identical — strategy only affects post-retirement!
    assert res_opt.yearly_results[0] == res_pp.yearly_results[0]

    # Retirement year (2027):
    # Under PER_PERSON, US Person pays 15% LTCG tax on gains above $65,550.
    assert res_pp.yearly_results[1].capital_gains_tax > 0.0

    # Under TAX_OPTIMAL, US Person's 0% LTCG room ($65,550 gain) is harvested first, then HK covers the rest at 0% CGT!
    yr1_opt = res_opt.yearly_results[1]
    assert yr1_opt.capital_gains_tax == pytest.approx(0.0, abs=1e-7)
    assert yr1_opt.gross_withdrawal == pytest.approx(200_000.0, abs=1e-7)
    assert yr1_opt.portfolio > res_pp.yearly_results[1].portfolio
    # Both US and HK accounts were drawn (US for 0% bracket harvesting, HK for the rest)
    assert yr1_opt.balances_by_person["US Person"] < res_opt.yearly_results[0].balances_by_person["US Person"]
    assert yr1_opt.balances_by_person["HK Person"] < res_opt.yearly_results[0].balances_by_person["HK Person"]


def test_tax_optimal_withdrawal_prefers_lower_effective_marginal_tax_between_two_us_people() -> None:
    base = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2026,
        people=(
            models.Person(
                id="p1",
                name="HighGain",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=350_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="HighGain Brokerage",
                        balance=1_000_000.0,
                        cost_basis=200_000.0,  # 80% gain ratio -> 12% eff tax in 15% bracket
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
            models.Person(
                id="p2",
                name="LowGain",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a2",
                        name="LowGain Brokerage",
                        balance=1_000_000.0,
                        cost_basis=800_000.0,  # 20% gain ratio -> 3% eff tax in 15% bracket
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )
    opt = replace(
        base,
        retirement_withdrawal_strategy=models.RetirementWithdrawalStrategy.TAX_OPTIMAL,
    )

    res_pp = calculator.project_retirement(base)
    res_opt = calculator.project_retirement(opt)

    # Under TAX_OPTIMAL, both US people fill their 0% LTCG brackets ($65,550/0.8 = $81,937.50 for HighGain
    # + $65,550/0.2 = $327,750 for LowGain -> total $409,687.50 tax-free capacity > $350,000 spending!)
    assert res_pp.yearly_results[0].capital_gains_tax > 25_000.0
    assert res_opt.yearly_results[0].capital_gains_tax == pytest.approx(0.0, abs=1e-6)


def test_max_post_retirement_expenses_analytical_zero_return() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2028,
        end_year=2030,
        inflation_rate=0.0,
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=100_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=1_000_000.0,
                        cost_basis=1_000_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )

    res = calculator.maximum_post_retirement_expenses_by_retirement_year(plan)

    assert res.display_currency == "USD"
    assert res.start_year == 2026
    assert res.retirement_years == (2026, 2027, 2028, 2029, 2030)
    assert res.configured_annual_expense_real == pytest.approx(100_000.0)
    assert res.target_success_rate is None
    expected = [200_000.0, 250_000.0, 1_000_000.0 / 3.0, 500_000.0, 1_000_000.0]
    for actual, exp_val in zip(res.max_annual_expenses_real, expected):
        assert actual is not None
        assert actual == pytest.approx(exp_val, rel=1e-5)


def test_max_post_retirement_expenses_real_vs_nominal_dataframe() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2028,
        end_year=2032,
        inflation_rate=0.03,
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=50_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=500_000.0,
                        cost_basis=500_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.05,
                        return_rate_post_retirement=0.04,
                    ),
                ),
            ),
        ),
    )

    res = calculator.maximum_post_retirement_expenses_by_retirement_year(plan)
    df_real = res.to_dataframe(models.DisplayUnits.REAL)
    df_nom = res.to_dataframe(models.DisplayUnits.NOMINAL)

    assert list(df_real.columns) == ["Retirement year", "Max annual expense", "Configured annual expense"]
    assert list(df_real["Retirement year"]) == list(range(2026, 2033))
    for idx, yr in enumerate(range(2026, 2033)):
        factor = 1.03 ** (yr - 2026)
        assert df_nom.iloc[idx]["Max annual expense"] == pytest.approx(
            df_real.iloc[idx]["Max annual expense"] * factor, rel=1e-9
        )
        assert df_nom.iloc[idx]["Configured annual expense"] == pytest.approx(
            df_real.iloc[idx]["Configured annual expense"] * factor, rel=1e-9
        )


def test_max_post_retirement_expenses_matches_projection_and_safe_year() -> None:
    plan = _make_plan(
        start_year=2026,
        retirement_year=2030,
        end_year=2038,
        inflation_rate=0.03,
        people=(
            models.Person(
                id="p1",
                name="US Saver",
                base_income=120_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=50_000.0,
                annual_expense_post_retirement=80_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=250_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                    ),
                ),
            ),
        ),
    )

    res = calculator.maximum_post_retirement_expenses_by_retirement_year(plan)
    for yr, max_exp in zip(res.retirement_years, res.max_annual_expenses_real):
        assert max_exp is not None and max_exp > 0.0
        surv_plan = replace(
            plan,
            assumptions=replace(plan.assumptions, retirement_year=yr),
            people=(replace(plan.people[0], annual_expense_post_retirement=max_exp * (1.0 - 1e-4)),),
        )
        fail_plan = replace(
            plan,
            assumptions=replace(plan.assumptions, retirement_year=yr),
            people=(replace(plan.people[0], annual_expense_post_retirement=max_exp * 1.001),),
        )
        assert calculator.project_retirement(surv_plan).year_money_runs_out is None
        assert calculator.project_retirement(fail_plan).year_money_runs_out is not None

    safe_from_curve = next(
        (
            yr
            for yr, exp in zip(res.retirement_years, res.max_annual_expenses_real)
            if exp is not None and exp >= res.configured_annual_expense_real - 1e-4
        ),
        None,
    )
    assert safe_from_curve == calculator.minimum_safe_retirement_year(plan)


def test_max_post_retirement_expenses_multi_person_proportional_equal_fallback_and_tax_optimal() -> None:
    mixed_ccy_plan = _make_plan(
        currencies={"USD": 1.0, "HKD": 0.1},
        people=(
            models.Person(
                id="p1",
                name="P1",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=100.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(),
            ),
            models.Person(
                id="p2",
                name="P2",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=3_000.0,
                annual_expense_currency="HKD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(),
            ),
        ),
    )
    assert calculator.post_retirement_expense_shares(mixed_ccy_plan) == pytest.approx((0.25, 0.75))

    zero_exp_plan = replace(
        mixed_ccy_plan,
        people=(
            replace(mixed_ccy_plan.people[0], annual_expense_post_retirement=0.0),
            replace(mixed_ccy_plan.people[1], annual_expense_post_retirement=0.0),
        ),
    )
    assert calculator.post_retirement_expense_shares(zero_exp_plan) == pytest.approx((0.5, 0.5))

    pp_plan = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2028,
        people=(
            models.Person(
                id="p1",
                name="US Person",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=100_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="US Brokerage",
                        balance=500_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.04,
                        return_rate_post_retirement=0.04,
                    ),
                ),
            ),
            models.Person(
                id="p2",
                name="HK Person",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=0.0,
                annual_expense_post_retirement=0.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a2",
                        name="HK Brokerage",
                        balance=500_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.04,
                        return_rate_post_retirement=0.04,
                    ),
                ),
            ),
        ),
    )
    opt_plan = replace(pp_plan, retirement_withdrawal_strategy=models.RetirementWithdrawalStrategy.TAX_OPTIMAL)

    res_pp = calculator.maximum_post_retirement_expenses_by_retirement_year(pp_plan)
    res_opt = calculator.maximum_post_retirement_expenses_by_retirement_year(opt_plan)
    for yr, e_pp, e_opt in zip(
        res_pp.retirement_years,
        res_pp.max_annual_expenses_real,
        res_opt.max_annual_expenses_real,
    ):
        assert e_pp is not None and e_opt is not None
        if yr < 2028:
            assert e_opt > e_pp
        else:
            # On 1-year total liquidation (2028), both accounts are 100% drained in the same year;
            # TAX_OPTIMAL drains HK in months 0-5 so US accrues 6 months of extra taxable gains.
            assert e_opt == pytest.approx(e_pp, rel=1e-3)


def test_max_post_retirement_expenses_accumulation_depletion_zero_balance_and_single_year() -> None:
    depleting_plan = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2030,
        people=(
            models.Person(
                id="p1",
                name="Deficit",
                base_income=0.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=30_000.0,
                annual_expense_post_retirement=10_000.0,
                annual_expense_currency="USD",
                income_growth=0.0,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=50_000.0,
                        cost_basis=50_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.0,
                        return_rate_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )
    dep_res = calculator.maximum_post_retirement_expenses_by_retirement_year(depleting_plan)
    assert dep_res.max_annual_expenses_real[0] == pytest.approx(10_000.0, rel=1e-5)
    assert dep_res.max_annual_expenses_real[1] == pytest.approx(5_000.0, rel=1e-5)
    assert dep_res.max_annual_expenses_real[2:] == (None, None, None)

    dep_df = dep_res.to_dataframe()
    assert dep_df["Max annual expense"].dtype.kind == "f"
    assert dep_df["Max annual expense"].isna().tolist() == [False, False, True, True, True]

    zero_bal_plan = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2028,
        people=(
            replace(
                depleting_plan.people[0],
                annual_expense_pre_retirement=0.0,
                accounts=(replace(depleting_plan.people[0].accounts[0], balance=0.0, cost_basis=0.0),),
            ),
        ),
    )
    assert calculator.maximum_post_retirement_expenses_by_retirement_year(zero_bal_plan).max_annual_expenses_real == (
        0.0,
        0.0,
        0.0,
    )

    no_acc_plan = replace(zero_bal_plan, people=(replace(zero_bal_plan.people[0], accounts=()),))
    assert calculator.maximum_post_retirement_expenses_by_retirement_year(no_acc_plan).max_annual_expenses_real == (
        0.0,
        0.0,
        0.0,
    )

    single_year_plan = _make_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2026,
        display_currency="HKD",
        currencies={"USD": 1.0, "HKD": 0.125},
        people=(
            replace(
                depleting_plan.people[0],
                annual_expense_pre_retirement=0.0,
                accounts=(replace(depleting_plan.people[0].accounts[0], balance=100_000.0, cost_basis=100_000.0),),
            ),
        ),
    )
    single_res = calculator.maximum_post_retirement_expenses_by_retirement_year(single_year_plan)
    assert single_res.retirement_years == (2026,)
    assert single_res.display_currency == "HKD"
    assert single_res.max_annual_expenses_real[0] == pytest.approx(800_000.0, rel=1e-5)


def test_max_post_retirement_expenses_deterministic_60_year_runtime_and_fast_path_equivalence() -> None:
    hk_single = _make_plan(
        start_year=2026,
        retirement_year=2028,
        end_year=2031,
        inflation_rate=0.03,
        people=(
            models.Person(
                id="p1",
                name="HK Single",
                base_income=100_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=40_000.0,
                annual_expense_post_retirement=120_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=1_000_000.0,
                        cost_basis=600_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                    ),
                ),
            ),
        ),
    )
    acc = hk_single.people[0].accounts[0]
    hk_split = replace(
        hk_single,
        people=(
            replace(
                hk_single.people[0],
                accounts=(
                    replace(acc, id="a1", name="Acc 1", balance=500_000.0, cost_basis=300_000.0, contribution_percent=0.5),
                    replace(acc, id="a2", name="Acc 2", balance=500_000.0, cost_basis=300_000.0, contribution_percent=0.5),
                ),
            ),
        ),
    )
    res_fast = calculator.maximum_post_retirement_expenses_by_retirement_year(hk_single)
    res_general = calculator.maximum_post_retirement_expenses_by_retirement_year(hk_split)
    for e_fast, e_gen in zip(res_fast.max_annual_expenses_real, res_general.max_annual_expenses_real):
        assert e_fast is not None and e_gen is not None
        assert e_fast == pytest.approx(e_gen, rel=1e-5)

    us_single = replace(
        hk_single,
        people=(
            replace(
                hk_single.people[0],
                name="US Single",
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(replace(acc, cost_basis=400_000.0),),
            ),
        ),
    )
    us_split = replace(
        us_single,
        people=(
            replace(
                us_single.people[0],
                accounts=(
                    replace(acc, id="a1", name="Acc 1", balance=500_000.0, cost_basis=200_000.0, contribution_percent=0.5),
                    replace(acc, id="a2", name="Acc 2", balance=500_000.0, cost_basis=200_000.0, contribution_percent=0.5),
                ),
            ),
        ),
    )
    res_us_fast = calculator.maximum_post_retirement_expenses_by_retirement_year(us_single)
    res_us_general = calculator.maximum_post_retirement_expenses_by_retirement_year(us_split)
    for e_fast, e_gen in zip(res_us_fast.max_annual_expenses_real, res_us_general.max_annual_expenses_real):
        assert e_fast is not None and e_gen is not None
        assert e_fast == pytest.approx(e_gen, rel=1e-5)

    us_hk_opt_single = models.RetirementPlan(
        assumptions=models.Assumptions(
            inflation_rate=0.03,
            start_year=2026,
            retirement_year=2028,
            end_year=2031,
        ),
        display_currency="USD",
        display_units=models.DisplayUnits.REAL,
        currencies={"USD": 1.0, "HKD": 0.128, "AUD": 0.66},
        people=(
            models.Person(
                id="p1",
                name="US Partner",
                base_income=120_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=50_000.0,
                annual_expense_post_retirement=90_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="US Brokerage",
                        balance=600_000.0,
                        cost_basis=250_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                    ),
                ),
            ),
            models.Person(
                id="p2",
                name="HK Partner",
                base_income=80_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=35_000.0,
                annual_expense_post_retirement=60_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a2",
                        name="HK Brokerage",
                        balance=400_000.0,
                        cost_basis=200_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                    ),
                ),
            ),
        ),
        retirement_withdrawal_strategy=models.RetirementWithdrawalStrategy.TAX_OPTIMAL,
    )
    us_acc = us_hk_opt_single.people[0].accounts[0]
    hk_acc = us_hk_opt_single.people[1].accounts[0]
    us_hk_opt_split = replace(
        us_hk_opt_single,
        people=(
            replace(
                us_hk_opt_single.people[0],
                accounts=(
                    replace(us_acc, id="a1", name="US 1", balance=300_000.0, cost_basis=125_000.0, contribution_percent=0.5),
                    replace(us_acc, id="a1b", name="US 2", balance=300_000.0, cost_basis=125_000.0, contribution_percent=0.5),
                ),
            ),
            replace(
                us_hk_opt_single.people[1],
                accounts=(
                    replace(hk_acc, id="a2", name="HK 1", balance=200_000.0, cost_basis=100_000.0, contribution_percent=0.5),
                    replace(hk_acc, id="a2b", name="HK 2", balance=200_000.0, cost_basis=100_000.0, contribution_percent=0.5),
                ),
            ),
        ),
    )
    res_opt_fast = calculator.maximum_post_retirement_expenses_by_retirement_year(us_hk_opt_single)
    res_opt_general = calculator.maximum_post_retirement_expenses_by_retirement_year(us_hk_opt_split)
    for e_fast, e_gen in zip(res_opt_fast.max_annual_expenses_real, res_opt_general.max_annual_expenses_real):
        assert e_fast is not None and e_gen is not None
        assert e_fast == pytest.approx(e_gen, rel=1e-5)

    hk_default = constants.default_plan()
    t0 = time.perf_counter()
    res_hk = calculator.maximum_post_retirement_expenses_by_retirement_year(hk_default)
    elapsed_hk = time.perf_counter() - t0
    assert len(res_hk.retirement_years) == 61

    us_ltcg = _make_plan(
        start_year=2026,
        retirement_year=2046,
        end_year=2086,
        inflation_rate=0.03,
        people=(
            models.Person(
                id="p1",
                name="US Retiree",
                base_income=120_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=50_000.0,
                annual_expense_post_retirement=90_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=1_000_000.0,
                        cost_basis=500_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                    ),
                ),
            ),
        ),
    )
    t1 = time.perf_counter()
    res_us = calculator.maximum_post_retirement_expenses_by_retirement_year(us_ltcg)
    elapsed_us = time.perf_counter() - t1
    assert len(res_us.retirement_years) == 61

    us_hk_tax_optimal = models.RetirementPlan(
        assumptions=models.Assumptions(
            inflation_rate=0.03,
            start_year=2026,
            retirement_year=2046,
            end_year=2086,
        ),
        display_currency="USD",
        display_units=models.DisplayUnits.REAL,
        currencies={"USD": 1.0, "HKD": 0.128, "AUD": 0.66},
        people=(
            models.Person(
                id="p1",
                name="US Retiree",
                base_income=120_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=50_000.0,
                annual_expense_post_retirement=90_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="US Brokerage",
                        balance=600_000.0,
                        cost_basis=250_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                    ),
                ),
            ),
            models.Person(
                id="p2",
                name="HK Partner",
                base_income=80_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=35_000.0,
                annual_expense_post_retirement=60_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a2",
                        name="HK Brokerage",
                        balance=400_000.0,
                        cost_basis=200_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                    ),
                ),
            ),
        ),
        retirement_withdrawal_strategy=models.RetirementWithdrawalStrategy.TAX_OPTIMAL,
    )
    t2 = time.perf_counter()
    res_opt = calculator.maximum_post_retirement_expenses_by_retirement_year(us_hk_tax_optimal)
    elapsed_opt = time.perf_counter() - t2
    assert len(res_opt.retirement_years) == 61

    print(
        f"\n[Det 61-yr runtimes] HK={elapsed_hk:.4f}s, "
        f"US_LTCG={elapsed_us:.4f}s, US_HK_TAX_OPTIMAL={elapsed_opt:.4f}s"
    )
    assert elapsed_hk < 0.05, f"61-yr det HK max-expense sweep took {elapsed_hk:.4f}s (must be < 0.05s)"
    assert elapsed_us < 0.30, f"61-yr det US LTCG max-expense sweep took {elapsed_us:.4f}s (must be < 0.30s)"
    assert elapsed_opt < 0.50, f"61-yr det US+HK TAX_OPTIMAL max-expense sweep took {elapsed_opt:.4f}s (must be < 0.50s)"
