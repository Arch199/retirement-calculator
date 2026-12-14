from __future__ import annotations

from dataclasses import replace
import math
import time

import numpy as np
import pytest

import calculator
import constants
import models
import monte_carlo


def _mc_plan(
    *,
    start_year: int = 2026,
    retirement_year: int = 2031,
    end_year: int = 2040,
    inflation_rate: float = 0.03,
    display_currency: str = "USD",
    num_simulations: int = 200,
    target_success_rate: float = 0.90,
    seed: int = 42,
    people: tuple[models.Person, ...],
) -> models.RetirementPlan:
    return models.RetirementPlan(
        assumptions=models.Assumptions(
            inflation_rate=inflation_rate,
            start_year=start_year,
            retirement_year=retirement_year,
            end_year=end_year,
        ),
        display_currency=display_currency,
        display_units=models.DisplayUnits.REAL,
        currencies={"USD": 1.0, "HKD": 0.128, "AUD": 0.66},
        people=people,
        monte_carlo=models.MonteCarloConfig(
            enabled=True,
            num_simulations=num_simulations,
            target_success_rate=target_success_rate,
            seed=seed,
        ),
    )


def test_lognormal_moments_match_expected_return_and_volatility() -> None:
    expected_cagr = 0.07
    volatility = 0.15
    mu_log, sigma_log = monte_carlo.lognormal_params(expected_cagr, volatility)

    # Exact analytical geometric mean (median) equals expected_cagr
    assert math.exp(mu_log) - 1.0 == pytest.approx(expected_cagr, abs=1e-12)

    rng = np.random.default_rng(12345)
    z = rng.standard_normal(50_000)
    gross_factors = np.exp(mu_log + sigma_log * z)
    annual_returns = gross_factors - 1.0

    assert np.all(gross_factors > 0.0)
    assert float(np.median(annual_returns)) == pytest.approx(expected_cagr, abs=0.004)
    assert float(np.std(annual_returns)) == pytest.approx(volatility, abs=0.004)
    # Implied arithmetic mean sits above geometric mean due to volatility
    assert float(np.mean(annual_returns)) > expected_cagr + 0.005


def test_zero_volatility_monte_carlo_matches_deterministic_across_scenarios() -> None:
    scenarios = [
        # 1. Single US retiree with accumulation + LTCG gross-up
        _mc_plan(
            num_simulations=20,
            people=(
                models.Person(
                    id="p1",
                    name="US",
                    base_income=120_000.0,
                    base_income_currency="USD",
                    annual_expense_pre_retirement=50_000.0,
                    annual_expense_post_retirement=120_000.0,
                    annual_expense_currency="USD",
                    income_growth=0.03,
                    tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                    accounts=(
                        models.Account(
                            id="a1",
                            name="Brokerage",
                            balance=300_000.0,
                            cost_basis=150_000.0,
                            currency="USD",
                            return_rate_pre_retirement=0.07,
                            return_rate_post_retirement=0.05,
                            volatility_pre_retirement=0.0,
                            volatility_post_retirement=0.0,
                        ),
                    ),
                ),
            ),
        ),
        # 2. Single HK retiree (0% CGT)
        _mc_plan(
            num_simulations=20,
            people=(
                models.Person(
                    id="p1",
                    name="HK",
                    base_income=1_200_000.0,
                    base_income_currency="HKD",
                    annual_expense_pre_retirement=400_000.0,
                    annual_expense_post_retirement=600_000.0,
                    annual_expense_currency="HKD",
                    income_growth=0.03,
                    tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                    accounts=(
                        models.Account(
                            id="a1",
                            name="Brokerage",
                            balance=5_000_000.0,
                            cost_basis=2_000_000.0,
                            currency="HKD",
                            return_rate_pre_retirement=0.06,
                            return_rate_post_retirement=0.04,
                            volatility_pre_retirement=0.0,
                            volatility_post_retirement=0.0,
                        ),
                    ),
                ),
            ),
        ),
        # 3. Multi-person household with pre-retirement deficit pooling and retirement spillover
        _mc_plan(
            num_simulations=20,
            people=(
                models.Person(
                    id="p1",
                    name="Earner",
                    base_income=90_000.0,
                    base_income_currency="USD",
                    annual_expense_pre_retirement=30_000.0,
                    annual_expense_post_retirement=110_000.0,
                    annual_expense_currency="USD",
                    income_growth=0.02,
                    tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                    accounts=(
                        models.Account(
                            id="a1",
                            name="Account 1",
                            balance=120_000.0,
                            cost_basis=60_000.0,
                            currency="USD",
                            return_rate_pre_retirement=0.06,
                            return_rate_post_retirement=0.04,
                            volatility_pre_retirement=0.0,
                            volatility_post_retirement=0.0,
                        ),
                    ),
                ),
                models.Person(
                    id="p2",
                    name="Partner",
                    base_income=0.0,
                    base_income_currency="USD",
                    annual_expense_pre_retirement=25_000.0,
                    annual_expense_post_retirement=40_000.0,
                    annual_expense_currency="USD",
                    income_growth=0.0,
                    tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                    accounts=(
                        models.Account(
                            id="a2",
                            name="Account 2",
                            balance=2_000_000.0,
                            cost_basis=1_500_000.0,
                            currency="USD",
                            return_rate_pre_retirement=0.05,
                            return_rate_post_retirement=0.03,
                            volatility_pre_retirement=0.0,
                            volatility_post_retirement=0.0,
                        ),
                    ),
                ),
            ),
        ),
        # 4. Depletion scenario
        _mc_plan(
            start_year=2026,
            retirement_year=2026,
            end_year=2035,
            num_simulations=20,
            people=(
                models.Person(
                    id="p1",
                    name="Depleter",
                    base_income=0.0,
                    base_income_currency="USD",
                    annual_expense_pre_retirement=0.0,
                    annual_expense_post_retirement=80_000.0,
                    annual_expense_currency="USD",
                    income_growth=0.0,
                    tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                    accounts=(
                        models.Account(
                            id="a1",
                            name="Brokerage",
                            balance=300_000.0,
                            cost_basis=100_000.0,
                            currency="USD",
                            return_rate_pre_retirement=0.04,
                            return_rate_post_retirement=0.04,
                            volatility_pre_retirement=0.0,
                            volatility_post_retirement=0.0,
                        ),
                    ),
                ),
            ),
        ),
    ]

    for plan in scenarios:
        det = calculator.project_retirement(plan)
        mc = monte_carlo.run_monte_carlo(plan)

        det_portfolios = [yr.portfolio for yr in det.yearly_results]
        for idx, expected in enumerate(det_portfolios):
            assert mc.percentile_10[idx] == pytest.approx(expected, rel=1e-6, abs=1e-6)
            assert mc.percentile_50[idx] == pytest.approx(expected, rel=1e-6, abs=1e-6)
            assert mc.percentile_90[idx] == pytest.approx(expected, rel=1e-6, abs=1e-6)

        if det.year_money_runs_out is None:
            assert mc.success_rate == 1.0
        else:
            assert mc.success_rate == 0.0
            assert all(y == det.year_money_runs_out for y in mc.depletion_years)

        det_req = calculator.minimum_required_portfolio_at_retirement(plan)
        mc_req = monte_carlo.minimum_required_portfolio_at_retirement_mc(plan)
        assert mc_req == pytest.approx(det_req, rel=1e-4)

        assert monte_carlo.minimum_safe_retirement_year_mc(plan) == calculator.minimum_safe_retirement_year(plan)


def test_monte_carlo_seed_reproducibility_and_percentile_order() -> None:
    plan = _mc_plan(
        num_simulations=150,
        seed=99,
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=100_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=40_000.0,
                annual_expense_post_retirement=90_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=500_000.0,
                        cost_basis=400_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                        volatility_pre_retirement=0.16,
                        volatility_post_retirement=0.12,
                    ),
                ),
            ),
        ),
    )

    res1 = monte_carlo.run_monte_carlo(plan)
    res2 = monte_carlo.run_monte_carlo(plan)
    res_other = monte_carlo.run_monte_carlo(replace(plan, monte_carlo=replace(plan.monte_carlo, seed=100)))

    assert res1 == res2
    assert res1.percentile_50 != res_other.percentile_50

    for i in range(len(res1.years)):
        assert res1.percentile_10[i] <= res1.percentile_25[i] <= res1.percentile_50[i]
        assert res1.percentile_50[i] <= res1.percentile_75[i] <= res1.percentile_90[i]


def test_monte_carlo_account_splitting_invariance() -> None:
    single_acc_plan = _mc_plan(
        num_simulations=200,
        seed=42,
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=100_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=40_000.0,
                annual_expense_post_retirement=80_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Combined",
                        balance=400_000.0,
                        cost_basis=200_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                        volatility_pre_retirement=0.15,
                        volatility_post_retirement=0.10,
                        contribution_percent=1.0,
                    ),
                ),
            ),
        ),
    )

    split_acc_plan = replace(
        single_acc_plan,
        people=(
            replace(
                single_acc_plan.people[0],
                accounts=(
                    models.Account(
                        id="a1",
                        name="Half 1",
                        balance=200_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                        volatility_pre_retirement=0.15,
                        volatility_post_retirement=0.10,
                        contribution_percent=0.5,
                    ),
                    models.Account(
                        id="a2",
                        name="Half 2",
                        balance=200_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                        volatility_pre_retirement=0.15,
                        volatility_post_retirement=0.10,
                        contribution_percent=0.5,
                    ),
                ),
            ),
        ),
    )

    res_single = monte_carlo.run_monte_carlo(single_acc_plan)
    res_split = monte_carlo.run_monte_carlo(split_acc_plan)

    assert res_single.success_rate == pytest.approx(res_split.success_rate)
    for i in range(len(res_single.years)):
        assert res_single.percentile_10[i] == pytest.approx(res_split.percentile_10[i], rel=1e-9)
        assert res_single.percentile_50[i] == pytest.approx(res_split.percentile_50[i], rel=1e-9)
        assert res_single.percentile_90[i] == pytest.approx(res_split.percentile_90[i], rel=1e-9)


def test_monte_carlo_target_success_rate_monotonicity_and_crn_consistency() -> None:
    base = _mc_plan(
        start_year=2026,
        retirement_year=2030,
        end_year=2045,
        num_simulations=200,
        seed=7,
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=150_000.0,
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
                        balance=500_000.0,
                        cost_basis=400_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                        volatility_pre_retirement=0.16,
                        volatility_post_retirement=0.12,
                    ),
                ),
            ),
        ),
    )

    p50 = replace(base, monte_carlo=replace(base.monte_carlo, target_success_rate=0.50))
    p80 = replace(base, monte_carlo=replace(base.monte_carlo, target_success_rate=0.80))
    p95 = replace(base, monte_carlo=replace(base.monte_carlo, target_success_rate=0.95))

    req50 = monte_carlo.minimum_required_portfolio_at_retirement_mc(p50)
    req80 = monte_carlo.minimum_required_portfolio_at_retirement_mc(p80)
    req95 = monte_carlo.minimum_required_portfolio_at_retirement_mc(p95)
    assert req50 is not None and req80 is not None and req95 is not None
    assert req50 <= req80 <= req95

    yr50 = monte_carlo.minimum_safe_retirement_year_mc(p50)
    yr80 = monte_carlo.minimum_safe_retirement_year_mc(p80)
    yr95 = monte_carlo.minimum_safe_retirement_year_mc(p95)
    assert yr50 is not None and yr80 is not None and yr95 is not None
    assert yr50 <= yr80 <= yr95

    # Verify Common Random Numbers consistency: running MC at yr80 hits >= 80% success
    verify_plan = replace(p80, assumptions=replace(p80.assumptions, retirement_year=yr80))
    assert monte_carlo.run_monte_carlo(verify_plan).success_rate >= 0.80


def test_monte_carlo_real_vs_nominal_percentile_dataframe() -> None:
    plan = _mc_plan(
        start_year=2026,
        retirement_year=2028,
        end_year=2030,
        inflation_rate=0.04,
        num_simulations=50,
        people=(
            models.Person(
                id="p1",
                name="Primary",
                base_income=50_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=20_000.0,
                annual_expense_post_retirement=30_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=500_000.0,
                        cost_basis=500_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                        volatility_pre_retirement=0.12,
                        volatility_post_retirement=0.10,
                    ),
                ),
            ),
        ),
    )

    mc = monte_carlo.run_monte_carlo(plan)
    df_real = mc.to_percentile_dataframe(models.DisplayUnits.REAL)
    df_nom = mc.to_percentile_dataframe(models.DisplayUnits.NOMINAL)

    for idx in range(len(df_real)):
        deflator = 1.04 ** (idx + 1)
        assert df_real.iloc[idx]["P50"] == pytest.approx(df_nom.iloc[idx]["P50"] / deflator)
        assert df_real.iloc[idx]["P10"] == pytest.approx(df_nom.iloc[idx]["P10"] / deflator)


def test_monte_carlo_500_sims_60_year_runtime_is_under_two_seconds() -> None:
    plan = _mc_plan(
        start_year=2026,
        retirement_year=2046,
        end_year=2086,
        num_simulations=500,
        target_success_rate=0.90,
        people=(
            models.Person(
                id="p1",
                name="Primary",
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
                        balance=300_000.0,
                        cost_basis=200_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                        volatility_pre_retirement=0.15,
                        volatility_post_retirement=0.10,
                    ),
                ),
            ),
        ),
    )

    t0 = time.perf_counter()
    mc_res = monte_carlo.run_monte_carlo(plan)
    req_mc = monte_carlo.minimum_required_portfolio_at_retirement_mc(plan)
    safe_yr_mc = monte_carlo.minimum_safe_retirement_year_mc(plan)
    elapsed = time.perf_counter() - t0

    assert mc_res.years[-1] == 2086
    assert req_mc is not None and req_mc > 0.0
    assert safe_yr_mc is not None
    assert elapsed < 2.0, f"500-sim 60-yr MC + solvers took {elapsed:.2f}s (must be < 2.0s)"


def test_zero_volatility_monte_carlo_matches_deterministic_for_tax_optimal_strategy() -> None:
    plan = replace(
        _mc_plan(
            start_year=2026,
            retirement_year=2028,
            end_year=2035,
            num_simulations=20,
            people=(
                models.Person(
                    id="p1",
                    name="US",
                    base_income=100_000.0,
                    base_income_currency="USD",
                    annual_expense_pre_retirement=40_000.0,
                    annual_expense_post_retirement=220_000.0,
                    annual_expense_currency="USD",
                    income_growth=0.02,
                    tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                    accounts=(
                        models.Account(
                            id="a1",
                            name="US Brokerage",
                            balance=800_000.0,
                            cost_basis=200_000.0,
                            currency="USD",
                            return_rate_pre_retirement=0.06,
                            return_rate_post_retirement=0.04,
                            volatility_pre_retirement=0.0,
                            volatility_post_retirement=0.0,
                        ),
                    ),
                ),
                models.Person(
                    id="p2",
                    name="HK",
                    base_income=60_000.0,
                    base_income_currency="USD",
                    annual_expense_pre_retirement=30_000.0,
                    annual_expense_post_retirement=50_000.0,
                    annual_expense_currency="USD",
                    income_growth=0.02,
                    tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                    accounts=(
                        models.Account(
                            id="a2",
                            name="HK Brokerage",
                            balance=300_000.0,
                            cost_basis=100_000.0,
                            currency="USD",
                            return_rate_pre_retirement=0.06,
                            return_rate_post_retirement=0.04,
                            volatility_pre_retirement=0.0,
                            volatility_post_retirement=0.0,
                        ),
                    ),
                ),
            ),
        ),
        retirement_withdrawal_strategy=models.RetirementWithdrawalStrategy.TAX_OPTIMAL,
    )

    det = calculator.project_retirement(plan)
    mc = monte_carlo.run_monte_carlo(plan)

    for idx, yr in enumerate(det.yearly_results):
        assert mc.percentile_50[idx] == pytest.approx(yr.portfolio, rel=1e-6, abs=1e-6)

    det_req = calculator.minimum_required_portfolio_at_retirement(plan)
    mc_req = monte_carlo.minimum_required_portfolio_at_retirement_mc(plan)
    assert mc_req == pytest.approx(det_req, rel=1e-4)
    assert monte_carlo.minimum_safe_retirement_year_mc(plan) == calculator.minimum_safe_retirement_year(plan)


def test_monte_carlo_median_aligns_with_deterministic_under_geometric_mean() -> None:
    plan = _mc_plan(
        start_year=2026,
        retirement_year=2046,
        end_year=2046,
        inflation_rate=0.0,
        num_simulations=2_000,
        seed=42,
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
                        name="VT",
                        balance=100_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.07,
                        volatility_pre_retirement=0.15,
                        volatility_post_retirement=0.15,
                    ),
                ),
            ),
        ),
    )

    det_end = calculator.project_retirement(plan).yearly_results[-1].portfolio
    mc_median_end = monte_carlo.run_monte_carlo(plan).percentile_50[-1]
    assert mc_median_end == pytest.approx(det_end, rel=0.05)


def test_max_post_retirement_expenses_mc_zero_volatility_matches_deterministic() -> None:
    base = _mc_plan(
        start_year=2026,
        retirement_year=2028,
        end_year=2032,
        num_simulations=20,
        target_success_rate=0.90,
        people=(
            models.Person(
                id="p1",
                name="US",
                base_income=100_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=40_000.0,
                annual_expense_post_retirement=120_000.0,
                annual_expense_currency="USD",
                income_growth=0.02,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="US Brokerage",
                        balance=600_000.0,
                        cost_basis=200_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.06,
                        return_rate_post_retirement=0.04,
                        volatility_pre_retirement=0.0,
                        volatility_post_retirement=0.0,
                    ),
                ),
            ),
            models.Person(
                id="p2",
                name="HK",
                base_income=60_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=30_000.0,
                annual_expense_post_retirement=40_000.0,
                annual_expense_currency="USD",
                income_growth=0.02,
                tax_regime=models.TaxRegimeId.HK_SALARIES_2025_26,
                accounts=(
                    models.Account(
                        id="a2",
                        name="HK Brokerage",
                        balance=300_000.0,
                        cost_basis=100_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.06,
                        return_rate_post_retirement=0.04,
                        volatility_pre_retirement=0.0,
                        volatility_post_retirement=0.0,
                    ),
                ),
            ),
        ),
    )

    for strategy in (
        models.RetirementWithdrawalStrategy.PER_PERSON,
        models.RetirementWithdrawalStrategy.TAX_OPTIMAL,
    ):
        plan = replace(base, retirement_withdrawal_strategy=strategy)
        det_res = calculator.maximum_post_retirement_expenses_by_retirement_year(plan)
        mc_res = monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(plan)
        assert mc_res.target_success_rate == pytest.approx(0.90)
        assert mc_res.retirement_years == det_res.retirement_years
        for d_val, m_val in zip(det_res.max_annual_expenses_real, mc_res.max_annual_expenses_real):
            assert d_val is not None and m_val is not None
            assert m_val == pytest.approx(d_val, rel=1e-6)


def test_max_post_retirement_expenses_mc_target_monotonicity_and_crn_consistency() -> None:
    base = _mc_plan(
        start_year=2026,
        retirement_year=2030,
        end_year=2036,
        inflation_rate=0.03,
        num_simulations=200,
        target_success_rate=0.80,
        people=(
            models.Person(
                id="p1",
                name="US Retiree",
                base_income=80_000.0,
                base_income_currency="USD",
                annual_expense_pre_retirement=40_000.0,
                annual_expense_post_retirement=90_000.0,
                annual_expense_currency="USD",
                income_growth=0.03,
                tax_regime=models.TaxRegimeId.US_FEDERAL_2026,
                accounts=(
                    models.Account(
                        id="a1",
                        name="Brokerage",
                        balance=800_000.0,
                        cost_basis=300_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                        volatility_pre_retirement=0.15,
                        volatility_post_retirement=0.10,
                    ),
                ),
            ),
        ),
    )
    p50 = replace(base, monte_carlo=replace(base.monte_carlo, target_success_rate=0.50))
    p80 = base
    p95 = replace(base, monte_carlo=replace(base.monte_carlo, target_success_rate=0.95))

    res50 = monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(p50)
    res80 = monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(p80)
    res95 = monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(p95)

    for e50, e80, e95 in zip(
        res50.max_annual_expenses_real,
        res80.max_annual_expenses_real,
        res95.max_annual_expenses_real,
    ):
        assert e50 is not None and e80 is not None and e95 is not None
        assert e50 >= e80 - 1e-6
        assert e80 >= e95 - 1e-6

    for idx in (0, 4, len(res80.retirement_years) - 1):
        yr = res80.retirement_years[idx]
        max_e = res80.max_annual_expenses_real[idx]
        assert max_e is not None and max_e > 0.0
        surv_plan = replace(
            p80,
            assumptions=replace(p80.assumptions, retirement_year=yr),
            people=(replace(p80.people[0], annual_expense_post_retirement=max_e * (1.0 - 1e-3)),),
        )
        fail_plan = replace(
            p80,
            assumptions=replace(p80.assumptions, retirement_year=yr),
            people=(replace(p80.people[0], annual_expense_post_retirement=max_e * 1.02),),
        )
        assert monte_carlo.run_monte_carlo(surv_plan).success_rate >= 0.80
        assert monte_carlo.run_monte_carlo(fail_plan).success_rate < 0.80

    safe_from_curve = next(
        (
            yr
            for yr, exp in zip(res80.retirement_years, res80.max_annual_expenses_real)
            if exp is not None and exp >= res80.configured_annual_expense_real - 1e-4
        ),
        None,
    )
    assert safe_from_curve == monte_carlo.minimum_safe_retirement_year_mc(p80)


def test_max_post_retirement_expenses_mc_hk_fast_path_matches_general_solver() -> None:
    hk_single = _mc_plan(
        start_year=2026,
        retirement_year=2030,
        end_year=2035,
        inflation_rate=0.03,
        num_simulations=200,
        target_success_rate=0.85,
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
                        cost_basis=1_000_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.07,
                        return_rate_post_retirement=0.05,
                        volatility_pre_retirement=0.15,
                        volatility_post_retirement=0.10,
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
                    replace(acc, id="a1", name="Acc 1", balance=500_000.0, cost_basis=500_000.0, contribution_percent=0.5),
                    replace(acc, id="a2", name="Acc 2", balance=500_000.0, cost_basis=500_000.0, contribution_percent=0.5),
                ),
            ),
        ),
    )

    res_fast = monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(hk_single)
    res_general = monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(hk_split)

    for e_fast, e_gen in zip(res_fast.max_annual_expenses_real, res_general.max_annual_expenses_real):
        assert e_fast is not None and e_gen is not None
        assert e_fast == pytest.approx(e_gen, rel=1e-4)

    for idx in (0, 5, len(res_fast.retirement_years) - 1):
        yr = res_fast.retirement_years[idx]
        max_e = res_fast.max_annual_expenses_real[idx]
        assert max_e is not None
        surv_plan = replace(
            hk_single,
            assumptions=replace(hk_single.assumptions, retirement_year=yr),
            people=(replace(hk_single.people[0], annual_expense_post_retirement=max_e * (1.0 - 1e-4)),),
        )
        fail_plan = replace(
            hk_single,
            assumptions=replace(hk_single.assumptions, retirement_year=yr),
            people=(replace(hk_single.people[0], annual_expense_post_retirement=max_e * 1.005),),
        )
        assert monte_carlo.run_monte_carlo(surv_plan).success_rate >= 0.85
        assert monte_carlo.run_monte_carlo(fail_plan).success_rate < 0.85


def test_max_post_retirement_expenses_mc_accumulation_failure_returns_none() -> None:
    plan = _mc_plan(
        start_year=2026,
        retirement_year=2026,
        end_year=2030,
        inflation_rate=0.0,
        num_simulations=100,
        target_success_rate=0.90,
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
                        balance=60_000.0,
                        cost_basis=60_000.0,
                        currency="USD",
                        return_rate_pre_retirement=0.04,
                        return_rate_post_retirement=0.04,
                        volatility_pre_retirement=0.20,
                        volatility_post_retirement=0.10,
                    ),
                ),
            ),
        ),
    )

    res = monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(plan)
    assert res.max_annual_expenses_real[0] is not None and res.max_annual_expenses_real[0] > 0.0
    assert res.max_annual_expenses_real[-2] is None
    assert res.max_annual_expenses_real[-1] is None


def test_max_post_retirement_expenses_mc_500_sims_60_year_runtime() -> None:
    hk_default = replace(
        constants.default_plan(),
        monte_carlo=models.MonteCarloConfig(
            enabled=True,
            num_simulations=500,
            target_success_rate=0.90,
            seed=42,
        ),
    )
    t0 = time.perf_counter()
    res_hk = monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(hk_default)
    elapsed_hk = time.perf_counter() - t0
    assert len(res_hk.retirement_years) == 61
    assert elapsed_hk < 3.0, f"500-sim 61-yr HK MC max-expense sweep took {elapsed_hk:.2f}s (must be < 3.0s)"

    us_ltcg = _mc_plan(
        start_year=2026,
        retirement_year=2046,
        end_year=2086,
        inflation_rate=0.03,
        num_simulations=500,
        target_success_rate=0.90,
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
                        volatility_pre_retirement=0.15,
                        volatility_post_retirement=0.10,
                    ),
                ),
            ),
        ),
    )
    t1 = time.perf_counter()
    res_us = monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(us_ltcg)
    elapsed_us = time.perf_counter() - t1
    assert len(res_us.retirement_years) == 61
    assert elapsed_us < 3.0, f"500-sim 61-yr US LTCG MC max-expense sweep took {elapsed_us:.2f}s (must be < 3.0s)"

    us_hk_tax_optimal = replace(
        _mc_plan(
            start_year=2026,
            retirement_year=2046,
            end_year=2086,
            inflation_rate=0.03,
            num_simulations=500,
            target_success_rate=0.90,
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
                            volatility_pre_retirement=0.15,
                            volatility_post_retirement=0.10,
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
                            volatility_pre_retirement=0.15,
                            volatility_post_retirement=0.10,
                        ),
                    ),
                ),
            ),
        ),
        retirement_withdrawal_strategy=models.RetirementWithdrawalStrategy.TAX_OPTIMAL,
    )
    t2 = time.perf_counter()
    res_opt = monte_carlo.maximum_post_retirement_expenses_by_retirement_year_mc(us_hk_tax_optimal)
    elapsed_opt = time.perf_counter() - t2
    print(
        f"\n[MC 500-sim 61-yr runtimes] HK={elapsed_hk:.3f}s, "
        f"US_LTCG={elapsed_us:.3f}s, US_HK_TAX_OPTIMAL={elapsed_opt:.3f}s"
    )
    assert len(res_opt.retirement_years) == 61
    assert elapsed_opt < 5.0, (
        f"500-sim 61-yr US+HK TAX_OPTIMAL MC max-expense sweep took {elapsed_opt:.2f}s (must be < 5.0s)"
    )



