from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import models


@dataclass(frozen=True)
class TaxBracket:
    up_to: float | None
    rate: float


@dataclass(frozen=True)
class TaxRegime:
    id: models.TaxRegimeId
    currency: str
    standard_allowance: float
    ordinary_brackets: tuple[TaxBracket, ...]
    standard_rate_cap_brackets: tuple[TaxBracket, ...] | None = None
    capital_gains_brackets: tuple[TaxBracket, ...] | None = None


TAX_REGIMES: dict[models.TaxRegimeId, TaxRegime] = {
    models.TaxRegimeId.US_FEDERAL_2026: TaxRegime(
        id=models.TaxRegimeId.US_FEDERAL_2026,
        currency="USD",
        standard_allowance=16_100.0,
        ordinary_brackets=(
            TaxBracket(up_to=12_400.0, rate=0.10),
            TaxBracket(up_to=50_400.0, rate=0.12),
            TaxBracket(up_to=105_700.0, rate=0.22),
            TaxBracket(up_to=201_775.0, rate=0.24),
            TaxBracket(up_to=256_225.0, rate=0.32),
            TaxBracket(up_to=640_600.0, rate=0.35),
            TaxBracket(up_to=None, rate=0.37),
        ),
        standard_rate_cap_brackets=None,
        capital_gains_brackets=(
            TaxBracket(up_to=49_450.0, rate=0.0),
            TaxBracket(up_to=545_500.0, rate=0.15),
            TaxBracket(up_to=None, rate=0.20),
        ),
    ),
    models.TaxRegimeId.HK_SALARIES_2025_26: TaxRegime(
        id=models.TaxRegimeId.HK_SALARIES_2025_26,
        currency="HKD",
        standard_allowance=132_000.0,
        ordinary_brackets=(
            TaxBracket(up_to=50_000.0, rate=0.02),
            TaxBracket(up_to=100_000.0, rate=0.06),
            TaxBracket(up_to=150_000.0, rate=0.10),
            TaxBracket(up_to=200_000.0, rate=0.14),
            TaxBracket(up_to=None, rate=0.17),
        ),
        standard_rate_cap_brackets=(
            TaxBracket(up_to=5_000_000.0, rate=0.15),
            TaxBracket(up_to=None, rate=0.16),
        ),
        capital_gains_brackets=None,  # Hong Kong does not tax capital gains.
    ),
}


def progressive_tax(amount: float, brackets: Sequence[TaxBracket]) -> float:
    """Compute marginal tax over ordered progressive brackets starting from 0."""
    taxable = max(0.0, float(amount))
    if taxable <= 0.0:
        return 0.0
    tax = 0.0
    lower_bound = 0.0
    for bracket in brackets:
        upper_bound = float("inf") if bracket.up_to is None else max(lower_bound, float(bracket.up_to))
        portion = max(0.0, min(taxable, upper_bound) - lower_bound)
        tax += portion * float(bracket.rate)
        lower_bound = upper_bound
        if taxable <= upper_bound:
            break
    return tax


def _scale_brackets_to_usd(
    brackets: Sequence[TaxBracket],
    currency: str,
    rates: Mapping[str, float],
    inflation_factor: float,
) -> tuple[TaxBracket, ...]:
    factor = max(0.0, float(inflation_factor))
    return tuple(
        TaxBracket(
            up_to=None
            if bracket.up_to is None
            else models.currency_to_usd(bracket.up_to, currency, rates) * factor,
            rate=bracket.rate,
        )
        for bracket in brackets
    )


def calculate_ordinary_income_tax(
    gross_ordinary_usd: float,
    regime_id: models.TaxRegimeId,
    rates: Mapping[str, float],
    inflation_factor: float,
) -> float:
    """Compute ordinary income tax in USD, including allowance/deduction and optional standard-rate cap."""
    gross = max(0.0, float(gross_ordinary_usd))
    if gross <= 0.0:
        return 0.0
    regime = TAX_REGIMES[regime_id]
    allowance_usd = models.currency_to_usd(regime.standard_allowance, regime.currency, rates) * max(
        0.0, float(inflation_factor)
    )
    taxable_ordinary = max(0.0, gross - allowance_usd)
    scaled_ordinary = _scale_brackets_to_usd(
        regime.ordinary_brackets, regime.currency, rates, inflation_factor
    )
    prog_tax = progressive_tax(taxable_ordinary, scaled_ordinary)
    if regime.standard_rate_cap_brackets is None:
        return prog_tax
    scaled_cap = _scale_brackets_to_usd(
        regime.standard_rate_cap_brackets, regime.currency, rates, inflation_factor
    )
    cap_tax = progressive_tax(gross, scaled_cap)
    return min(prog_tax, cap_tax)


def effective_capital_gains_schedule_usd(
    ordinary_income_usd: float,
    regime_id: models.TaxRegimeId,
    rates: Mapping[str, float],
    inflation_factor: float,
) -> tuple[tuple[float | None, float], ...]:
    """
    Build ordered (gain_upper_bound_usd, marginal_rate) intervals for total realized
    capital gains G >= 0 stacked above the person's ordinary income for the year.
    """
    regime = TAX_REGIMES[regime_id]
    if regime.capital_gains_brackets is None:
        return ((None, 0.0),)

    factor = max(0.0, float(inflation_factor))
    allowance_usd = models.currency_to_usd(regime.standard_allowance, regime.currency, rates) * factor
    gross_ordinary = max(0.0, float(ordinary_income_usd))
    unused_deduction = max(0.0, allowance_usd - gross_ordinary)
    taxable_ordinary = max(0.0, gross_ordinary - allowance_usd)

    raw_intervals: list[tuple[float | None, float]] = []
    if unused_deduction > 0.0:
        raw_intervals.append((unused_deduction, 0.0))

    for bracket in regime.capital_gains_brackets:
        if bracket.up_to is None:
            raw_intervals.append((None, bracket.rate))
        else:
            threshold_usd = models.currency_to_usd(bracket.up_to, regime.currency, rates) * factor
            if threshold_usd > taxable_ordinary:
                raw_intervals.append((unused_deduction + (threshold_usd - taxable_ordinary), bracket.rate))

    merged: list[tuple[float | None, float]] = []
    for upper, rate in raw_intervals:
        if merged and merged[-1][1] == rate and merged[-1][0] is not None:
            merged[-1] = (upper, rate)
        else:
            merged.append((upper, rate))
    return tuple(merged)


def incremental_capital_gains_tax(
    realized_gain_usd: float,
    ytd_realized_gains_usd: float,
    schedule: Sequence[tuple[float | None, float]],
) -> float:
    """Return marginal capital gains tax on an additional realized gain given YTD gains."""
    gain = max(0.0, float(realized_gain_usd))
    if gain <= 0.0:
        return 0.0
    start_g = max(0.0, float(ytd_realized_gains_usd))
    end_g = start_g + gain

    tax = 0.0
    lower_g = 0.0
    for upper_g, rate in schedule:
        upper = float("inf") if upper_g is None else max(lower_g, float(upper_g))
        portion = max(0.0, min(end_g, upper) - max(start_g, lower_g))
        tax += portion * float(rate)
        lower_g = upper
        if end_g <= upper:
            break
    return tax


def calculate_capital_gains_tax(
    ordinary_income_usd: float,
    capital_gains_usd: float,
    regime_id: models.TaxRegimeId,
    rates: Mapping[str, float],
    inflation_factor: float,
) -> float:
    """Compute annual capital gains tax in USD stacked on top of ordinary income."""
    gains = max(0.0, float(capital_gains_usd))
    if gains <= 0.0:
        return 0.0
    schedule = effective_capital_gains_schedule_usd(
        ordinary_income_usd=ordinary_income_usd,
        regime_id=regime_id,
        rates=rates,
        inflation_factor=inflation_factor,
    )
    return incremental_capital_gains_tax(gains, 0.0, schedule)


def solve_gross_withdrawal_for_net_need(
    net_need_usd: float,
    gain_ratio: float,
    ytd_realized_gains_usd: float,
    schedule: Sequence[tuple[float | None, float]],
) -> tuple[float, float]:
    """
    Solve exactly for (gross_withdrawal_usd, incremental_tax_usd) such that
    gross_withdrawal_usd - incremental_tax_usd == net_need_usd.
    """
    net_remaining = max(0.0, float(net_need_usd))
    if net_remaining <= 0.0:
        return 0.0, 0.0

    clamped_gain_ratio = min(1.0, max(0.0, float(gain_ratio)))
    if clamped_gain_ratio <= 0.0:
        return net_remaining, 0.0

    g_cursor = max(0.0, float(ytd_realized_gains_usd))
    total_gross = 0.0
    total_tax = 0.0

    for upper_g, rate in schedule:
        eff_tax_on_gross = clamped_gain_ratio * float(rate)
        net_factor = 1.0 - eff_tax_on_gross
        if net_factor <= 0.0:
            raise ValueError("Effective capital gains tax rate on withdrawal cannot reach or exceed 100%.")

        if upper_g is None:
            gross_chunk = net_remaining / net_factor
            total_gross += gross_chunk
            total_tax += gross_chunk * eff_tax_on_gross
            net_remaining = 0.0
            break

        upper = float(upper_g)
        if g_cursor >= upper:
            continue

        available_gain_room = upper - g_cursor
        max_gross_in_bracket = available_gain_room / clamped_gain_ratio
        max_net_in_bracket = max_gross_in_bracket * net_factor

        if net_remaining <= max_net_in_bracket:
            gross_chunk = net_remaining / net_factor
            total_gross += gross_chunk
            total_tax += gross_chunk * eff_tax_on_gross
            net_remaining = 0.0
            break

        total_gross += max_gross_in_bracket
        total_tax += max_gross_in_bracket * eff_tax_on_gross
        net_remaining -= max_net_in_bracket
        g_cursor = upper

    return total_gross, total_tax
