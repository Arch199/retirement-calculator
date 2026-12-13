from __future__ import annotations

import pytest

import models
import taxes


USD_RATES = {"USD": 1.0, "HKD": 0.128, "AUD": 0.66}


def test_us_2026_ordinary_income_tax_with_standard_deduction() -> None:
    regime = models.TaxRegimeId.US_FEDERAL_2026

    assert taxes.calculate_ordinary_income_tax(0.0, regime, USD_RATES, 1.0) == pytest.approx(0.0)
    assert taxes.calculate_ordinary_income_tax(16_100.0, regime, USD_RATES, 1.0) == pytest.approx(0.0)
    assert taxes.calculate_ordinary_income_tax(28_500.0, regime, USD_RATES, 1.0) == pytest.approx(1_240.0)
    # 100,000 - 16,100 = 83,900 taxable: 12400*0.10 + 38000*0.12 + 33500*0.22 = 13170
    assert taxes.calculate_ordinary_income_tax(100_000.0, regime, USD_RATES, 1.0) == pytest.approx(13_170.0)


def test_us_2026_pure_capital_gains_tax() -> None:
    regime = models.TaxRegimeId.US_FEDERAL_2026

    # 16,100 standard deduction + 49,450 0% LTCG bracket = 65,550 tax-free
    assert taxes.calculate_capital_gains_tax(0.0, 65_550.0, regime, USD_RATES, 1.0) == pytest.approx(0.0)
    # 100,000 gain -> (100,000 - 16,100 - 49,450) * 0.15 = 5,167.50
    assert taxes.calculate_capital_gains_tax(0.0, 100_000.0, regime, USD_RATES, 1.0) == pytest.approx(5_167.50)
    # 600,000 gain -> taxable = 583,900 -> 496,050 * 0.15 + 38,400 * 0.20 = 82,087.50
    assert taxes.calculate_capital_gains_tax(0.0, 600_000.0, regime, USD_RATES, 1.0) == pytest.approx(82_087.50)


def test_us_2026_capital_gains_stacked_on_ordinary_income() -> None:
    regime = models.TaxRegimeId.US_FEDERAL_2026

    # Ordinary 56,100 -> 40,000 taxable -> 9,450 left in 0% LTCG bracket -> 10,550 at 15%
    assert taxes.calculate_capital_gains_tax(56_100.0, 20_000.0, regime, USD_RATES, 1.0) == pytest.approx(1_582.50)

    # Ordinary 10,000 -> unused deduction 6,100 absorbs part of 60,000 gain -> 53,900 taxable gain
    # (53,900 - 49,450) * 0.15 = 667.50
    assert taxes.calculate_capital_gains_tax(10_000.0, 60_000.0, regime, USD_RATES, 1.0) == pytest.approx(667.50)


def test_us_2026_tax_brackets_and_deduction_are_inflation_indexed() -> None:
    regime = models.TaxRegimeId.US_FEDERAL_2026

    base_ordinary = taxes.calculate_ordinary_income_tax(100_000.0, regime, USD_RATES, 1.0)
    inflated_ordinary = taxes.calculate_ordinary_income_tax(200_000.0, regime, USD_RATES, 2.0)
    assert inflated_ordinary == pytest.approx(2.0 * base_ordinary)

    base_cg = taxes.calculate_capital_gains_tax(40_000.0, 80_000.0, regime, USD_RATES, 1.0)
    inflated_cg = taxes.calculate_capital_gains_tax(80_000.0, 160_000.0, regime, USD_RATES, 2.0)
    assert inflated_cg == pytest.approx(2.0 * base_cg)


def test_hk_2025_26_salaries_tax_allowance_and_two_tier_standard_rate_cap() -> None:
    regime = models.TaxRegimeId.HK_SALARIES_2025_26
    hkd_to_usd = USD_RATES["HKD"]

    assert taxes.calculate_ordinary_income_tax(132_000.0 * hkd_to_usd, regime, USD_RATES, 1.0) == pytest.approx(0.0)
    # 332,000 HKD -> 200,000 NCI -> 16,000 HKD tax
    assert taxes.calculate_ordinary_income_tax(332_000.0 * hkd_to_usd, regime, USD_RATES, 1.0) == pytest.approx(16_000.0 * hkd_to_usd)
    # 800,000 HKD -> 668,000 NCI -> 16,000 + 468,000*0.17 = 95,560 HKD tax
    assert taxes.calculate_ordinary_income_tax(800_000.0 * hkd_to_usd, regime, USD_RATES, 1.0) == pytest.approx(95_560.0 * hkd_to_usd)
    # Exact break-even at 2,022,000 HKD -> 303,300 HKD
    assert taxes.calculate_ordinary_income_tax(2_022_000.0 * hkd_to_usd, regime, USD_RATES, 1.0) == pytest.approx(303_300.0 * hkd_to_usd)
    # Standard rate cap at 3,000,000 HKD -> 450,000 HKD (15%), lower than progressive 469,560
    assert taxes.calculate_ordinary_income_tax(3_000_000.0 * hkd_to_usd, regime, USD_RATES, 1.0) == pytest.approx(450_000.0 * hkd_to_usd)
    # Two-tiered standard rate at 6,000,000 HKD -> 5M * 15% + 1M * 16% = 910,000 HKD
    assert taxes.calculate_ordinary_income_tax(6_000_000.0 * hkd_to_usd, regime, USD_RATES, 1.0) == pytest.approx(910_000.0 * hkd_to_usd)


def test_hk_2025_26_capital_gains_tax_is_always_zero() -> None:
    regime = models.TaxRegimeId.HK_SALARIES_2025_26
    for gain in (0.0, 100_000.0, 10_000_000.0):
        assert taxes.calculate_capital_gains_tax(50_000.0, gain, regime, USD_RATES, 1.0) == 0.0


@pytest.mark.parametrize(
    ("target_net", "gain_ratio", "ytd_gains", "ordinary"),
    [
        (40_000.0, 0.5, 0.0, 0.0),
        (150_000.0, 0.8, 0.0, 0.0),
        (800_000.0, 0.9, 0.0, 0.0),
        (100_000.0, 0.6, 50_000.0, 40_000.0),
        (50_000.0, 0.0, 0.0, 0.0),
        (50_000.0, 1.0, 20_000.0, 10_000.0),
    ],
)
def test_solve_gross_withdrawal_exact_gross_up_us(
    target_net: float, gain_ratio: float, ytd_gains: float, ordinary: float
) -> None:
    regime = models.TaxRegimeId.US_FEDERAL_2026
    schedule = taxes.effective_capital_gains_schedule_usd(ordinary, regime, USD_RATES, 1.0)

    gross, inc_tax = taxes.solve_gross_withdrawal_for_net_need(target_net, gain_ratio, ytd_gains, schedule)

    realized_gain = gross * gain_ratio
    expected_tax = (
        taxes.calculate_capital_gains_tax(ordinary, ytd_gains + realized_gain, regime, USD_RATES, 1.0)
        - taxes.calculate_capital_gains_tax(ordinary, ytd_gains, regime, USD_RATES, 1.0)
    )
    assert inc_tax == pytest.approx(expected_tax, abs=1e-7)
    assert gross - inc_tax == pytest.approx(target_net, abs=1e-7)


def test_monthly_gross_up_telescopes_to_annual_capital_gains_tax() -> None:
    regime = models.TaxRegimeId.US_FEDERAL_2026
    schedule = taxes.effective_capital_gains_schedule_usd(0.0, regime, USD_RATES, 1.0)
    monthly_net = 10_000.0
    gain_ratio = 0.75

    ytd_gains = 0.0
    total_tax = 0.0
    for _ in range(12):
        gross, inc_tax = taxes.solve_gross_withdrawal_for_net_need(monthly_net, gain_ratio, ytd_gains, schedule)
        ytd_gains += gross * gain_ratio
        total_tax += inc_tax

    annual_tax_check = taxes.calculate_capital_gains_tax(0.0, ytd_gains, regime, USD_RATES, 1.0)
    assert total_tax == pytest.approx(annual_tax_check, abs=1e-7)


def test_solve_gross_withdrawal_hk_has_zero_tax() -> None:
    schedule = taxes.effective_capital_gains_schedule_usd(
        0.0, models.TaxRegimeId.HK_SALARIES_2025_26, USD_RATES, 1.0
    )
    gross, inc_tax = taxes.solve_gross_withdrawal_for_net_need(50_000.0, 0.9, 0.0, schedule)
    assert gross == pytest.approx(50_000.0)
    assert inc_tax == pytest.approx(0.0)
