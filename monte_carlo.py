from __future__ import annotations

from dataclasses import replace
import math
from typing import Sequence

import numpy as np

import calculator
import models
import taxes


_EPS = 1e-9
_DUST_EPS = 1e-12


def lognormal_params(expected_return: float, volatility: float) -> tuple[float, float]:
    """
    Convert expected compound annual return (geometric mean / CAGR) g and annual
    return standard deviation sigma into log-return parameters (mu_log, sigma_log)
    such that:
      Median[exp(mu_log + sigma_log * Z)] = 1 + g
      Std[exp(mu_log + sigma_log * Z)] = sigma
    for Z ~ N(0, 1).
    """
    gross_median = 1.0 + float(expected_return)
    if gross_median <= 0.0:
        raise ValueError(f"Expected return must be greater than -100% (got {expected_return}).")
    mu_log = math.log(gross_median)
    vol = max(0.0, float(volatility))
    if vol <= 0.0:
        return mu_log, 0.0
    k = (vol * vol) / (gross_median * gross_median)
    # Var[exp(mu + sigma_log * Z)] = gross_median^2 * x * (x - 1) = vol^2, where x = exp(sigma_log^2)
    x = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * k))
    sigma_log = math.sqrt(math.log(x))
    return mu_log, sigma_log


def generate_market_shocks(num_simulations: int, num_years: int, seed: int) -> np.ndarray:
    """
    Generate a reproducible (num_simulations, num_years, 12) cube of i.i.d. N(0, 1) shocks.
    """
    rng = np.random.default_rng(int(seed))
    return rng.standard_normal((int(num_simulations), int(num_years), 12))


def _precompute_growth_factors(
    plan: models.RetirementPlan,
    shocks: np.ndarray,
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    """
    Precompute per-account annual accumulation (num_years, num_sims) and monthly
    retirement (num_years, 12, num_sims) gross return factors in contiguous layout
    so inner loops never strided-slice or recompute np.exp.
    """
    num_sims, num_years, _ = shocks.shape
    shocks_contiguous = np.ascontiguousarray(np.transpose(shocks, (1, 2, 0)))
    annual_shocks = shocks_contiguous.sum(axis=1) / math.sqrt(12.0)

    pre_growth: list[list[np.ndarray]] = []
    post_growth: list[list[np.ndarray]] = []
    for person in plan.people:
        p_pre: list[np.ndarray] = []
        p_post: list[np.ndarray] = []
        for acc in person.accounts:
            mu_a, sig_a = lognormal_params(acc.return_rate_pre_retirement, acc.volatility_pre_retirement)
            if sig_a == 0.0:
                p_pre.append(np.full((num_years, num_sims), math.exp(mu_a), dtype=np.float64))
            else:
                p_pre.append(np.exp(mu_a + sig_a * annual_shocks))

            mu_r, sig_r = lognormal_params(acc.return_rate_post_retirement, acc.volatility_post_retirement)
            mu_m = mu_r / 12.0
            sig_m = sig_r / math.sqrt(12.0)
            if sig_m == 0.0:
                p_post.append(np.full((num_years, 12, num_sims), math.exp(mu_m), dtype=np.float64))
            else:
                p_post.append(np.exp(mu_m + sig_m * shocks_contiguous))
        pre_growth.append(p_pre)
        post_growth.append(p_post)
    return pre_growth, post_growth


def _incremental_cg_tax_vec(
    realized_gain: np.ndarray,
    ytd_gains: np.ndarray,
    schedule: tuple[tuple[float | None, float], ...],
) -> np.ndarray:
    start_g = np.maximum(0.0, ytd_gains)
    end_g = start_g + np.maximum(0.0, realized_gain)
    tax = np.zeros_like(realized_gain, dtype=np.float64)
    lower_g = 0.0
    for upper_g, rate in schedule:
        if upper_g is None:
            portion = np.maximum(0.0, end_g - np.maximum(start_g, lower_g))
            tax += portion * float(rate)
            break
        upper = max(lower_g, float(upper_g))
        portion = np.maximum(0.0, np.minimum(end_g, upper) - np.maximum(start_g, lower_g))
        tax += portion * float(rate)
        lower_g = upper
    return tax


def _apply_pro_rata_reduction(
    balances: list[np.ndarray],
    bases: list[np.ndarray],
    total_bal: np.ndarray,
    actual_gross: np.ndarray | float,
) -> None:
    if len(balances) == 1:
        b = balances[0]
        c = bases[0]
        new_b = b - actual_gross
        if float(new_b.min()) > _DUST_EPS:
            c *= new_b / b
            b[:] = new_b
            return
        tiny = new_b <= _DUST_EPS
        pos = ~tiny
        if np.any(pos):
            c[pos] *= new_b[pos] / b[pos]
            b[pos] = new_b[pos]
        if np.any(tiny):
            b[tiny] = 0.0
            c[tiny] = 0.0
        return

    fraction = np.where(
        total_bal > _DUST_EPS,
        np.minimum(1.0, actual_gross / np.maximum(total_bal, _DUST_EPS)),
        0.0,
    )
    rem_frac = np.where(fraction >= 1.0 - _DUST_EPS, 0.0, 1.0 - fraction)
    for b, c in zip(balances, bases):
        b *= rem_frac
        c *= rem_frac
        tiny = b < _DUST_EPS
        if np.any(tiny):
            b[tiny] = 0.0
            c[tiny] = 0.0


def _withdraw_from_person_vec(
    balances: list[np.ndarray],
    bases: list[np.ndarray],
    ytd_gains: np.ndarray,
    target_net: np.ndarray | float,
    schedule: tuple[tuple[float | None, float], ...],
) -> np.ndarray:
    """
    Vectorized pro-rata withdrawal for one person across all N simulations.
    Mutates `balances`, `bases`, and `ytd_gains` in place and returns `unmet_net` (shape (N,)).
    """
    num_sims = ytd_gains.shape[0]
    if isinstance(target_net, (int, float)):
        target_scalar = float(target_net)
        if target_scalar <= _DUST_EPS:
            return np.zeros(num_sims, dtype=np.float64)
        if not balances:
            return np.full(num_sims, target_scalar, dtype=np.float64)
        target_arr: np.ndarray | None = None
    else:
        target_scalar = -1.0
        target_arr = target_net
        if not balances or not np.any(target_arr > _DUST_EPS):
            return np.maximum(0.0, target_arr)

    if len(balances) == 1:
        total_bal = balances[0]
        total_basis = bases[0]
    else:
        total_bal = np.zeros(num_sims, dtype=np.float64)
        total_basis = np.zeros(num_sims, dtype=np.float64)
        for b, c in zip(balances, bases):
            total_bal += b
            total_basis += c

    # Fast path 1: zero capital gains tax schedule (e.g. Hong Kong).
    if schedule == ((None, 0.0),):
        if target_arr is None:
            if float(total_bal.min()) > target_scalar + _DUST_EPS:
                _apply_pro_rata_reduction(balances, bases, total_bal, target_scalar)
                return np.zeros(num_sims, dtype=np.float64)
            actual_gross = np.minimum(target_scalar, total_bal)
            unmet = np.maximum(0.0, target_scalar - actual_gross)
        else:
            has_need = target_arr > _DUST_EPS
            actual_gross = np.where(has_need, np.minimum(target_arr, total_bal), 0.0)
            unmet = np.where(has_need, np.maximum(0.0, target_arr - actual_gross), 0.0)
        _apply_pro_rata_reduction(balances, bases, total_bal, actual_gross)
        return unmet

    gain_ratio = np.clip(
        (total_bal - total_basis) / np.maximum(total_bal, _DUST_EPS),
        0.0,
        1.0,
    )

    # Fast path 2: guaranteed inside the 0% bracket for every simulation this withdrawal.
    if schedule[0][1] == 0.0 and schedule[0][0] is not None:
        upper0 = float(schedule[0][0])
        if target_arr is None:
            if float(np.max(ytd_gains + target_scalar * gain_ratio)) <= upper0:
                if float(total_bal.min()) > target_scalar + _DUST_EPS:
                    ytd_gains += target_scalar * gain_ratio
                    _apply_pro_rata_reduction(balances, bases, total_bal, target_scalar)
                    return np.zeros(num_sims, dtype=np.float64)
                actual_gross = np.minimum(target_scalar, total_bal)
                unmet = np.maximum(0.0, target_scalar - actual_gross)
                ytd_gains += actual_gross * gain_ratio
                _apply_pro_rata_reduction(balances, bases, total_bal, actual_gross)
                return unmet
        elif float(np.max(ytd_gains + target_arr * gain_ratio)) <= upper0:
            actual_gross = np.minimum(np.maximum(0.0, target_arr), total_bal)
            unmet = np.maximum(0.0, target_arr - actual_gross)
            ytd_gains += actual_gross * gain_ratio
            _apply_pro_rata_reduction(balances, bases, total_bal, actual_gross)
            return unmet

    target_vec = np.full(num_sims, target_scalar, dtype=np.float64) if target_arr is None else target_arr

    has_gain = gain_ratio > 0.0
    safe_gr = np.where(has_gain, gain_ratio, 1.0)

    net_rem = np.maximum(0.0, target_vec)
    g_cur = np.maximum(0.0, ytd_gains)
    req_gross = np.where(~has_gain, net_rem, 0.0)
    req_tax = np.zeros(num_sims, dtype=np.float64)
    net_rem = np.where(~has_gain, 0.0, net_rem)

    for upper_g, rate in schedule:
        eff_tax = gain_ratio * float(rate)
        net_factor = 1.0 - eff_tax
        if upper_g is None:
            active = net_rem > 0.0
            if np.any(active):
                gross_chunk = np.where(active, net_rem / net_factor, 0.0)
                req_gross += gross_chunk
                req_tax += gross_chunk * eff_tax
            break

        upper = float(upper_g)
        active = (net_rem > 0.0) & (g_cur < upper)
        if not np.any(active):
            continue

        avail_room = np.maximum(0.0, upper - g_cur)
        max_gross = avail_room / safe_gr
        max_net = max_gross * net_factor
        fits = active & (net_rem <= max_net)
        overflow = active & (~fits)

        if np.any(fits):
            gross_chunk = np.where(fits, net_rem / net_factor, 0.0)
            req_gross += gross_chunk
            req_tax += gross_chunk * eff_tax
            net_rem = np.where(fits, 0.0, net_rem)

        if np.any(overflow):
            req_gross = np.where(overflow, req_gross + max_gross, req_gross)
            req_tax = np.where(overflow, req_tax + max_gross * eff_tax, req_tax)
            net_rem = np.where(overflow, net_rem - max_net, net_rem)
            g_cur = np.where(overflow, upper, g_cur)

    has_need_and_bal = (target_vec > _DUST_EPS) & (total_bal > _DUST_EPS)
    covered = has_need_and_bal & (req_gross <= total_bal)
    capped = has_need_and_bal & (req_gross > total_bal)

    if not np.any(capped):
        actual_gross = np.where(covered, req_gross, 0.0)
        actual_tax = np.where(covered, req_tax, 0.0)
    else:
        capped_gain = total_bal * gain_ratio
        capped_tax = _incremental_cg_tax_vec(capped_gain, ytd_gains, schedule)
        actual_gross = np.where(covered, req_gross, np.where(capped, total_bal, 0.0))
        actual_tax = np.where(covered, req_tax, np.where(capped, capped_tax, 0.0))

    actual_net = actual_gross - actual_tax
    unmet = np.where(target_vec > _DUST_EPS, np.maximum(0.0, target_vec - actual_net), 0.0)
    ytd_gains += actual_gross * gain_ratio
    _apply_pro_rata_reduction(balances, bases, total_bal, actual_gross)
    return unmet


def _withdraw_with_spillover_vec(
    person_balances: list[list[np.ndarray]],
    person_bases: list[list[np.ndarray]],
    ytd_gains_by_person: list[np.ndarray],
    needs_by_person: list[np.ndarray | float],
    schedules: list[tuple[tuple[float | None, float], ...]],
) -> np.ndarray:
    if len(person_balances) == 1:
        return _withdraw_from_person_vec(
            person_balances[0],
            person_bases[0],
            ytd_gains_by_person[0],
            needs_by_person[0],
            schedules[0],
        )

    num_sims = ytd_gains_by_person[0].shape[0]
    total_unmet = np.zeros(num_sims, dtype=np.float64)

    for p_idx in range(len(person_balances)):
        need = needs_by_person[p_idx]
        has_need = (need > _DUST_EPS) if isinstance(need, (int, float)) else np.any(need > _DUST_EPS)
        if has_need:
            total_unmet += _withdraw_from_person_vec(
                person_balances[p_idx],
                person_bases[p_idx],
                ytd_gains_by_person[p_idx],
                need,
                schedules[p_idx],
            )

    while np.any(total_unmet > _DUST_EPS):
        person_totals: list[np.ndarray] = []
        total_remaining = np.zeros(num_sims, dtype=np.float64)
        for p_idx in range(len(person_balances)):
            p_tot = np.zeros(num_sims, dtype=np.float64)
            for b in person_balances[p_idx]:
                p_tot += b
            person_totals.append(p_tot)
            total_remaining += p_tot

        can_spill = (total_unmet > _DUST_EPS) & (total_remaining > _DUST_EPS)
        if not np.any(can_spill):
            break

        need_to_alloc = np.where(can_spill, total_unmet, 0.0)
        next_unmet = np.where(~can_spill, total_unmet, 0.0)
        safe_total = np.maximum(total_remaining, _DUST_EPS)

        for p_idx in range(len(person_balances)):
            if not np.any(person_totals[p_idx] > _DUST_EPS):
                continue
            share = np.where(can_spill & (person_totals[p_idx] > _DUST_EPS), person_totals[p_idx] / safe_total, 0.0)
            if np.any(share > 0.0):
                next_unmet += _withdraw_from_person_vec(
                    person_balances[p_idx],
                    person_bases[p_idx],
                    ytd_gains_by_person[p_idx],
                    need_to_alloc * share,
                    schedules[p_idx],
                )
        total_unmet = next_unmet

    return total_unmet


def _step_accumulation_year_vec(
    plan: models.RetirementPlan,
    person_balances: list[list[np.ndarray]],
    person_bases: list[list[np.ndarray]],
    ytd_gains_by_person: list[np.ndarray],
    pre_growth: list[list[np.ndarray]],
    year_index: int,
    first_depletion_idx: np.ndarray,
) -> None:
    num_sims = first_depletion_idx.shape[0]
    assumptions = plan.assumptions
    rates = plan.currencies
    inflation_factor = (1.0 + assumptions.inflation_rate) ** year_index

    for ytd in ytd_gains_by_person:
        ytd.fill(0.0)

    for p_idx, person in enumerate(plan.people):
        for a_idx in range(len(person.accounts)):
            person_balances[p_idx][a_idx] *= pre_growth[p_idx][a_idx][year_index]

    ordinary_incomes: list[float] = []
    net_cash_by_person: list[float] = []
    for person in plan.people:
        inc_usd = models.currency_to_usd(person.base_income, person.base_income_currency, rates) * (
            (1.0 + person.income_growth) ** year_index
        )
        exp_usd = (
            models.currency_to_usd(person.annual_expense_pre_retirement, person.annual_expense_currency, rates)
            * inflation_factor
        )
        inc_tax_usd = taxes.calculate_ordinary_income_tax(
            gross_ordinary_usd=inc_usd,
            regime_id=person.tax_regime,
            rates=rates,
            inflation_factor=inflation_factor,
        )
        ordinary_incomes.append(inc_usd)
        net_cash_by_person.append(inc_usd - inc_tax_usd - exp_usd)

    total_surplus = sum(max(0.0, c) for c in net_cash_by_person)
    total_deficit = sum(max(0.0, -c) for c in net_cash_by_person)

    if total_surplus >= total_deficit:
        if total_surplus > _DUST_EPS:
            scale = (total_surplus - total_deficit) / total_surplus
            for p_idx, person in enumerate(plan.people):
                cash = net_cash_by_person[p_idx]
                if cash <= _DUST_EPS or not person.accounts:
                    continue
                deposit = cash * scale
                for a_idx, acc in enumerate(person.accounts):
                    alloc = deposit * acc.contribution_percent
                    person_balances[p_idx][a_idx] += alloc
                    person_bases[p_idx][a_idx] += alloc
    else:
        remaining_deficit = total_deficit - total_surplus
        deficit_scale = remaining_deficit / total_deficit if total_deficit > _DUST_EPS else 0.0
        needs: list[np.ndarray | float] = [
            (-cash) * deficit_scale if cash < -_DUST_EPS else 0.0
            for cash in net_cash_by_person
        ]
        schedules = [
            taxes.effective_capital_gains_schedule_usd(
                ordinary_income_usd=ordinary_incomes[p_idx],
                regime_id=person.tax_regime,
                rates=rates,
                inflation_factor=inflation_factor,
            )
            for p_idx, person in enumerate(plan.people)
        ]
        shortfall = _withdraw_with_spillover_vec(
            person_balances=person_balances,
            person_bases=person_bases,
            ytd_gains_by_person=ytd_gains_by_person,
            needs_by_person=needs,
            schedules=schedules,
        )
        depleted_now = (first_depletion_idx == -1) & (shortfall > _EPS)
        if np.any(depleted_now):
            first_depletion_idx[depleted_now] = year_index


def _person_totals_and_gain_ratios_vec(
    person_balances: list[list[np.ndarray]],
    person_bases: list[list[np.ndarray]],
    num_sims: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    totals: list[np.ndarray] = []
    gain_ratios: list[np.ndarray] = []
    for balances, bases in zip(person_balances, person_bases):
        if not balances:
            totals.append(np.zeros(num_sims, dtype=np.float64))
            gain_ratios.append(np.zeros(num_sims, dtype=np.float64))
        elif len(balances) == 1:
            bal = balances[0]
            bas = bases[0]
            totals.append(bal)
            gain_ratios.append(np.clip((bal - bas) / np.maximum(bal, _DUST_EPS), 0.0, 1.0))
        else:
            bal = np.zeros(num_sims, dtype=np.float64)
            bas = np.zeros(num_sims, dtype=np.float64)
            for b, c in zip(balances, bases):
                bal += b
                bas += c
            totals.append(bal)
            gain_ratios.append(np.clip((bal - bas) / np.maximum(bal, _DUST_EPS), 0.0, 1.0))
    return totals, gain_ratios


def _active_bracket_info_vec(
    total_bal: np.ndarray,
    gain_ratio: np.ndarray,
    ytd_gains: np.ndarray,
    schedule: tuple[tuple[float | None, float], ...],
) -> tuple[np.ndarray, np.ndarray]:
    num_sims = total_bal.shape[0]
    eff_rate = np.full(num_sims, float("inf"), dtype=np.float64)
    max_net = np.zeros(num_sims, dtype=np.float64)

    has_bal = total_bal > _DUST_EPS
    if not np.any(has_bal):
        return eff_rate, max_net

    zero_gain = has_bal & (gain_ratio <= _DUST_EPS)
    if np.any(zero_gain):
        eff_rate[zero_gain] = 0.0
        max_net[zero_gain] = total_bal[zero_gain]

    pending = has_bal & (~zero_gain)
    safe_gr = np.where(gain_ratio > _DUST_EPS, gain_ratio, 1.0)
    for upper_g, rate in schedule:
        if not np.any(pending):
            break
        if upper_g is None:
            er = gain_ratio * float(rate)
            eff_rate = np.where(pending, er, eff_rate)
            max_net = np.where(pending, float("inf"), max_net)
            pending = np.zeros(num_sims, dtype=bool)
            break
        upper = float(upper_g)
        in_bracket = pending & (ytd_gains < upper - _DUST_EPS)
        if np.any(in_bracket):
            er = gain_ratio * float(rate)
            avail_gain = np.maximum(0.0, upper - ytd_gains)
            mn = (avail_gain / safe_gr) * (1.0 - er)
            eff_rate = np.where(in_bracket, er, eff_rate)
            max_net = np.where(in_bracket, mn, max_net)
            pending = pending & (~in_bracket)

    if np.any(pending):
        last_rate = float(schedule[-1][1])
        eff_rate = np.where(pending, gain_ratio * last_rate, eff_rate)
        max_net = np.where(pending, float("inf"), max_net)

    return eff_rate, max_net


def _withdraw_tax_optimal_vec(
    person_balances: list[list[np.ndarray]],
    person_bases: list[list[np.ndarray]],
    ytd_gains_by_person: list[np.ndarray],
    total_need: np.ndarray | float,
    schedules: list[tuple[tuple[float | None, float], ...]],
) -> np.ndarray:
    num_sims = ytd_gains_by_person[0].shape[0]
    if isinstance(total_need, (int, float)):
        if float(total_need) <= _DUST_EPS:
            return np.zeros(num_sims, dtype=np.float64)
        unmet = np.full(num_sims, float(total_need), dtype=np.float64)
    else:
        if not np.any(total_need > _DUST_EPS):
            return np.zeros(num_sims, dtype=np.float64)
        unmet = np.maximum(0.0, total_need).copy()

    num_people = len(person_balances)
    if num_people == 1:
        return _withdraw_from_person_vec(
            person_balances[0],
            person_bases[0],
            ytd_gains_by_person[0],
            total_need,
            schedules[0],
        )

    # Tier 1: Fill expiring 0% capital-gains brackets first.
    totals, gain_ratios = _person_totals_and_gain_ratios_vec(person_balances, person_bases, num_sims)
    totals_stale = False
    tier1_caps: list[np.ndarray | None] = [None] * num_people
    sum_t1 = np.zeros(num_sims, dtype=np.float64)
    for p_idx in range(num_people):
        sched = schedules[p_idx]
        if sched[0][1] != 0.0 or sched[0][0] is None:
            continue
        upper0 = float(sched[0][0])
        bal = totals[p_idx]
        gr = gain_ratios[p_idx]
        ytd = ytd_gains_by_person[p_idx]
        elig = (bal > _DUST_EPS) & (gr > _DUST_EPS) & (ytd < upper0 - _DUST_EPS)
        if np.any(elig):
            cap = np.where(
                elig,
                np.minimum(bal, np.maximum(0.0, upper0 - ytd) / np.maximum(gr, _DUST_EPS)),
                0.0,
            )
            tier1_caps[p_idx] = cap
            sum_t1 += cap

    active_t1 = (unmet > _DUST_EPS) & (sum_t1 > _DUST_EPS)
    if np.any(active_t1):
        covered_t1 = np.zeros(num_sims, dtype=np.float64)
        non_none_t1 = [p_idx for p_idx, cap in enumerate(tier1_caps) if cap is not None]
        if len(non_none_t1) == 1:
            p_idx = non_none_t1[0]
            cap = tier1_caps[p_idx]
            assert cap is not None
            alloc = np.where(active_t1, np.minimum(unmet, cap), 0.0)
            if np.any(alloc > _DUST_EPS):
                left = _withdraw_from_person_vec(
                    person_balances[p_idx],
                    person_bases[p_idx],
                    ytd_gains_by_person[p_idx],
                    alloc,
                    schedules[p_idx],
                )
                covered_t1 += np.maximum(0.0, alloc - left)
                totals_stale = True
        else:
            safe_sum_t1 = np.maximum(sum_t1, _DUST_EPS)
            for p_idx in non_none_t1:
                cap = tier1_caps[p_idx]
                assert cap is not None
                alloc = np.where(
                    active_t1 & (cap > _DUST_EPS),
                    np.where(sum_t1 <= unmet + _DUST_EPS, cap, unmet * (cap / safe_sum_t1)),
                    0.0,
                )
                if np.any(alloc > _DUST_EPS):
                    left = _withdraw_from_person_vec(
                        person_balances[p_idx],
                        person_bases[p_idx],
                        ytd_gains_by_person[p_idx],
                        alloc,
                        schedules[p_idx],
                    )
                    covered_t1 += np.maximum(0.0, alloc - left)
                    totals_stale = True
        unmet = np.maximum(0.0, unmet - covered_t1)

    # Tier 2: Draw from permanent 0% CGT regimes or zero-gain accounts.
    if np.any(unmet > _DUST_EPS):
        if totals_stale:
            totals, gain_ratios = _person_totals_and_gain_ratios_vec(person_balances, person_bases, num_sims)
            totals_stale = False
        tier2_bals: list[np.ndarray | None] = [None] * num_people
        sum_t2 = np.zeros(num_sims, dtype=np.float64)
        for p_idx in range(num_people):
            bal = totals[p_idx]
            if not np.any(bal > _DUST_EPS):
                continue
            if schedules[p_idx] == ((None, 0.0),):
                elig_bal = np.where(bal > _DUST_EPS, bal, 0.0)
            else:
                elig_bal = np.where((bal > _DUST_EPS) & (gain_ratios[p_idx] <= _DUST_EPS), bal, 0.0)
            if np.any(elig_bal > _DUST_EPS):
                tier2_bals[p_idx] = elig_bal
                sum_t2 += elig_bal

        active_t2 = (unmet > _DUST_EPS) & (sum_t2 > _DUST_EPS)
        if np.any(active_t2):
            covered_t2 = np.zeros(num_sims, dtype=np.float64)
            non_none_t2 = [p_idx for p_idx, elig_bal in enumerate(tier2_bals) if elig_bal is not None]
            if len(non_none_t2) == 1:
                p_idx = non_none_t2[0]
                elig_bal = tier2_bals[p_idx]
                assert elig_bal is not None
                alloc = np.where(active_t2, np.minimum(unmet, elig_bal), 0.0)
                if np.any(alloc > _DUST_EPS):
                    left = _withdraw_from_person_vec(
                        person_balances[p_idx],
                        person_bases[p_idx],
                        ytd_gains_by_person[p_idx],
                        alloc,
                        schedules[p_idx],
                    )
                    covered_t2 += np.maximum(0.0, alloc - left)
                    totals_stale = True
            else:
                safe_sum_t2 = np.maximum(sum_t2, _DUST_EPS)
                for p_idx in non_none_t2:
                    elig_bal = tier2_bals[p_idx]
                    assert elig_bal is not None
                    alloc = np.where(
                        active_t2 & (elig_bal > _DUST_EPS),
                        np.where(sum_t2 <= unmet + _DUST_EPS, elig_bal, unmet * (elig_bal / safe_sum_t2)),
                        0.0,
                    )
                    if np.any(alloc > _DUST_EPS):
                        left = _withdraw_from_person_vec(
                            person_balances[p_idx],
                            person_bases[p_idx],
                            ytd_gains_by_person[p_idx],
                            alloc,
                            schedules[p_idx],
                        )
                        covered_t2 += np.maximum(0.0, alloc - left)
                        totals_stale = True
            unmet = np.maximum(0.0, unmet - covered_t2)

    # Tier 3: Draw from remaining accounts in ascending order of effective marginal CGT rate.
    while np.any(unmet > _DUST_EPS):
        if totals_stale:
            totals, gain_ratios = _person_totals_and_gain_ratios_vec(person_balances, person_bases, num_sims)
        totals_stale = True
        total_rem = np.zeros(num_sims, dtype=np.float64)
        for bal in totals:
            total_rem += bal

        active = (unmet > _DUST_EPS) & (total_rem > _DUST_EPS)
        if not np.any(active):
            break

        eff_rates: list[np.ndarray] = []
        max_nets: list[np.ndarray] = []
        for p_idx in range(num_people):
            er, mn = _active_bracket_info_vec(
                totals[p_idx], gain_ratios[p_idx], ytd_gains_by_person[p_idx], schedules[p_idx]
            )
            eff_rates.append(er)
            max_nets.append(mn)

        min_eff = eff_rates[0]
        for p_idx in range(1, num_people):
            min_eff = np.minimum(min_eff, eff_rates[p_idx])

        chosen_masks: list[np.ndarray] = []
        chosen_bal_sum = np.zeros(num_sims, dtype=np.float64)
        for p_idx in range(num_people):
            mask = active & (totals[p_idx] > _DUST_EPS) & (eff_rates[p_idx] <= min_eff + 1e-9)
            chosen_masks.append(mask)
            chosen_bal_sum += np.where(mask, totals[p_idx], 0.0)

        safe_chosen_sum = np.maximum(chosen_bal_sum, _DUST_EPS)
        covered_now = np.zeros(num_sims, dtype=np.float64)
        for p_idx in range(num_people):
            mask = chosen_masks[p_idx]
            if not np.any(mask):
                continue
            alloc = np.where(
                mask,
                np.minimum(unmet * (totals[p_idx] / safe_chosen_sum), max_nets[p_idx]),
                0.0,
            )
            if np.any(alloc > _DUST_EPS):
                left = _withdraw_from_person_vec(
                    person_balances[p_idx],
                    person_bases[p_idx],
                    ytd_gains_by_person[p_idx],
                    alloc,
                    schedules[p_idx],
                )
                covered_now += np.maximum(0.0, alloc - left)

        if not np.any(covered_now > _DUST_EPS):
            break
        unmet = np.maximum(0.0, unmet - covered_now)

    return unmet


def _step_retirement_year_vec(
    plan: models.RetirementPlan,
    person_balances: list[list[np.ndarray]],
    person_bases: list[list[np.ndarray]],
    ytd_gains_by_person: list[np.ndarray],
    post_growth: list[list[np.ndarray]],
    year_index: int,
    first_depletion_idx: np.ndarray,
    annual_expenses_real_usd: Sequence[float | np.ndarray] | None = None,
    growth_year_offset: int = 0,
    schedules_override: list[tuple[tuple[float | None, float], ...]] | None = None,
    sim_indices: np.ndarray | None = None,
) -> None:
    num_sims = first_depletion_idx.shape[0]
    assumptions = plan.assumptions
    rates = plan.currencies
    inflation_factor = (1.0 + assumptions.inflation_rate) ** year_index

    for ytd in ytd_gains_by_person:
        ytd.fill(0.0)

    monthly_needs: list[np.ndarray | float] = []
    for p_idx, person in enumerate(plan.people):
        if annual_expenses_real_usd is not None:
            base_exp = annual_expenses_real_usd[p_idx]
            if isinstance(base_exp, np.ndarray):
                monthly_needs.append(base_exp * (inflation_factor / 12.0))
            else:
                monthly_needs.append((float(base_exp) * inflation_factor) / 12.0)
        else:
            monthly_needs.append(
                (
                    models.currency_to_usd(
                        person.annual_expense_post_retirement, person.annual_expense_currency, rates
                    )
                    * inflation_factor
                )
                / 12.0
            )

    if monthly_needs and any(isinstance(n, np.ndarray) for n in monthly_needs):
        total_monthly_need: np.ndarray | float = np.zeros(num_sims, dtype=np.float64)
        for n in monthly_needs:
            total_monthly_need += n
    else:
        total_monthly_need = float(sum(float(n) for n in monthly_needs))

    schedules = (
        schedules_override
        if schedules_override is not None
        else [
            taxes.effective_capital_gains_schedule_usd(
                ordinary_income_usd=0.0,
                regime_id=person.tax_regime,
                rates=rates,
                inflation_factor=inflation_factor,
            )
            for person in plan.people
        ]
    )

    use_tax_optimal = (
        plan.retirement_withdrawal_strategy is models.RetirementWithdrawalStrategy.TAX_OPTIMAL
    )
    year_shortfall = np.zeros(num_sims, dtype=np.float64)
    growth_y_idx = year_index - growth_year_offset
    for month in range(12):
        if use_tax_optimal:
            unmet = _withdraw_tax_optimal_vec(
                person_balances=person_balances,
                person_bases=person_bases,
                ytd_gains_by_person=ytd_gains_by_person,
                total_need=total_monthly_need,
                schedules=schedules,
            )
        else:
            unmet = _withdraw_with_spillover_vec(
                person_balances=person_balances,
                person_bases=person_bases,
                ytd_gains_by_person=ytd_gains_by_person,
                needs_by_person=monthly_needs,
                schedules=schedules,
            )
        if np.any(unmet > _EPS):
            year_shortfall += unmet
        for p_idx, person in enumerate(plan.people):
            for a_idx in range(len(person.accounts)):
                factors = post_growth[p_idx][a_idx][growth_y_idx, month]
                if sim_indices is not None:
                    factors = factors[sim_indices]
                person_balances[p_idx][a_idx] *= factors

    depleted_now = (first_depletion_idx == -1) & (year_shortfall > _EPS)
    if np.any(depleted_now):
        first_depletion_idx[depleted_now] = year_index


def _initial_arrays_usd(plan: models.RetirementPlan, num_sims: int) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    rates = plan.currencies
    balances = [
        [
            np.full(num_sims, models.currency_to_usd(acc.balance, acc.currency, rates), dtype=np.float64)
            for acc in person.accounts
        ]
        for person in plan.people
    ]
    bases = [
        [
            np.full(num_sims, models.currency_to_usd(acc.cost_basis, acc.currency, rates), dtype=np.float64)
            for acc in person.accounts
        ]
        for person in plan.people
    ]
    return balances, bases


def _simulate_paths(
    plan: models.RetirementPlan,
    pre_growth: list[list[np.ndarray]],
    post_growth: list[list[np.ndarray]],
    num_sims: int,
    num_total_years: int,
    *,
    start_year_index: int = 0,
    initial_balances_usd: list[list[np.ndarray]] | None = None,
    initial_bases_usd: list[list[np.ndarray]] | None = None,
    initial_depletion_idx: np.ndarray | None = None,
    max_failures: int | None = None,
    compute_percentiles: bool = True,
) -> tuple[float, tuple[int | None, ...], np.ndarray | None]:
    assumptions = plan.assumptions
    num_people = len(plan.people)

    if initial_balances_usd is not None and initial_bases_usd is not None:
        person_balances = [[arr.copy() for arr in acc_list] for acc_list in initial_balances_usd]
        person_bases = [[arr.copy() for arr in acc_list] for acc_list in initial_bases_usd]
    else:
        person_balances, person_bases = _initial_arrays_usd(plan, num_sims)

    first_depletion_idx = (
        initial_depletion_idx.copy()
        if initial_depletion_idx is not None
        else np.full(num_sims, -1, dtype=np.int64)
    )
    ytd_gains_by_person = [np.zeros(num_sims, dtype=np.float64) for _ in range(num_people)]
    num_sim_years = num_total_years - start_year_index
    portfolios_history = np.empty((num_sim_years, num_sims), dtype=np.float64) if compute_percentiles else None

    for local_idx in range(num_sim_years):
        year_index = start_year_index + local_idx
        year = assumptions.start_year + year_index
        is_retired = year >= assumptions.retirement_year

        if is_retired:
            _step_retirement_year_vec(
                plan=plan,
                person_balances=person_balances,
                person_bases=person_bases,
                ytd_gains_by_person=ytd_gains_by_person,
                post_growth=post_growth,
                year_index=year_index,
                first_depletion_idx=first_depletion_idx,
            )
        else:
            _step_accumulation_year_vec(
                plan=plan,
                person_balances=person_balances,
                person_bases=person_bases,
                ytd_gains_by_person=ytd_gains_by_person,
                pre_growth=pre_growth,
                year_index=year_index,
                first_depletion_idx=first_depletion_idx,
            )

        if max_failures is not None and int(np.count_nonzero(first_depletion_idx >= 0)) > max_failures:
            return 0.0, (), None

        if portfolios_history is not None:
            year_total = np.zeros(num_sims, dtype=np.float64)
            for acc_list in person_balances:
                for b in acc_list:
                    year_total += b
            portfolios_history[local_idx] = year_total

    success_rate = float(np.mean(first_depletion_idx == -1))
    depletion_years = tuple(
        None if idx < 0 else assumptions.start_year + int(idx)
        for idx in first_depletion_idx
    ) if compute_percentiles else ()
    return success_rate, depletion_years, portfolios_history


def run_monte_carlo(plan: models.RetirementPlan) -> models.MonteCarloResult:
    errors = models.validate_plan(plan)
    if errors:
        raise ValueError(" ".join(errors))

    assumptions = plan.assumptions
    num_years = assumptions.end_year - assumptions.start_year + 1
    num_sims = plan.monte_carlo.num_simulations
    shocks = generate_market_shocks(
        num_simulations=num_sims,
        num_years=num_years,
        seed=plan.monte_carlo.seed,
    )
    pre_growth, post_growth = _precompute_growth_factors(plan, shocks)
    success_rate, depletion_years, portfolios_usd = _simulate_paths(
        plan=plan,
        pre_growth=pre_growth,
        post_growth=post_growth,
        num_sims=num_sims,
        num_total_years=num_years,
        start_year_index=0,
        compute_percentiles=True,
    )
    assert portfolios_usd is not None

    rate = models.currency_to_usd(1.0, plan.display_currency, plan.currencies)
    portfolios_display = portfolios_usd / rate
    q = np.percentile(portfolios_display, [10.0, 25.0, 50.0, 75.0, 90.0], axis=1)

    years = tuple(assumptions.start_year + idx for idx in range(num_years))
    phases = tuple(
        models.Phase.RETIREMENT if yr >= assumptions.retirement_year else models.Phase.ACCUMULATION
        for yr in years
    )

    return models.MonteCarloResult(
        display_currency=plan.display_currency,
        start_year=assumptions.start_year,
        inflation_rate=assumptions.inflation_rate,
        years=years,
        phases=phases,
        success_rate=success_rate,
        percentile_10=tuple(float(v) for v in q[0]),
        percentile_25=tuple(float(v) for v in q[1]),
        percentile_50=tuple(float(v) for v in q[2]),
        percentile_75=tuple(float(v) for v in q[3]),
        percentile_90=tuple(float(v) for v in q[4]),
        depletion_years=depletion_years,
    )


def minimum_required_portfolio_at_retirement_mc(
    plan: models.RetirementPlan,
    display_units: models.DisplayUnits | None = None,
) -> float | None:
    """
    Solve for the minimum portfolio balance entering `retirement_year` required to
    achieve at least `plan.monte_carlo.target_success_rate` through `end_year`.
    """
    errors = models.validate_plan(plan)
    if errors:
        raise ValueError(" ".join(errors))

    units = plan.display_units if display_units is None else display_units
    assumptions = plan.assumptions
    ret_start_idx = assumptions.retirement_year - assumptions.start_year
    end_idx = assumptions.end_year - assumptions.start_year

    total_post_ret_expenses = 0.0
    for year_index in range(ret_start_idx, end_idx + 1):
        inf_fac = (1.0 + assumptions.inflation_rate) ** year_index
        for person in plan.people:
            total_post_ret_expenses += (
                models.currency_to_usd(
                    person.annual_expense_post_retirement, person.annual_expense_currency, plan.currencies
                )
                * inf_fac
            )
    if total_post_ret_expenses <= _DUST_EPS:
        return 0.0

    template = calculator.retirement_entry_template(plan)
    if not template:
        return None

    num_years = assumptions.end_year - assumptions.start_year + 1
    num_sims = plan.monte_carlo.num_simulations
    target = plan.monte_carlo.target_success_rate
    max_failures = int(math.floor(num_sims * (1.0 - target) + 1e-12))

    shocks = generate_market_shocks(num_sims, num_years, plan.monte_carlo.seed)
    pre_growth, post_growth = _precompute_growth_factors(plan, shocks)

    init_bal = [[np.zeros(num_sims, dtype=np.float64) for _ in person.accounts] for person in plan.people]
    init_basis = [[np.zeros(num_sims, dtype=np.float64) for _ in person.accounts] for person in plan.people]

    def meets_target(candidate_usd: float) -> bool:
        for p_idx, a_idx, weight, basis_ratio in template:
            bal = candidate_usd * weight
            init_bal[p_idx][a_idx].fill(bal)
            init_basis[p_idx][a_idx].fill(bal * basis_ratio)

        success_rate, _, _ = _simulate_paths(
            plan=plan,
            pre_growth=pre_growth,
            post_growth=post_growth,
            num_sims=num_sims,
            num_total_years=num_years,
            start_year_index=ret_start_idx,
            initial_balances_usd=init_bal,
            initial_bases_usd=init_basis,
            max_failures=max_failures,
            compute_percentiles=False,
        )
        return success_rate >= target - 1e-12

    if meets_target(0.0):
        return 0.0

    lo = 0.0
    hi = max(1.0, total_post_ret_expenses * 2.0)
    found_upper = False
    for _ in range(60):
        if meets_target(hi):
            found_upper = True
            break
        lo = hi
        hi *= 2.0

    if not found_upper:
        return None

    for _ in range(40):
        if (hi - lo) <= 1e-5 * max(1.0, hi):
            break
        mid = 0.5 * (lo + hi)
        if meets_target(mid):
            hi = mid
        else:
            lo = mid

    required_display = models.usd_to_currency(hi, plan.display_currency, plan.currencies)
    if units is models.DisplayUnits.REAL:
        required_display /= (1.0 + assumptions.inflation_rate) ** ret_start_idx
    return required_display


def minimum_safe_retirement_year_mc(plan: models.RetirementPlan) -> int | None:
    """
    Return the earliest retirement year in [start_year, end_year] whose Monte Carlo
    success rate meets or exceeds `plan.monte_carlo.target_success_rate`.
    """
    errors = models.validate_plan(plan)
    if errors:
        raise ValueError(" ".join(errors))

    assumptions = plan.assumptions
    num_years = assumptions.end_year - assumptions.start_year + 1
    num_sims = plan.monte_carlo.num_simulations
    target = plan.monte_carlo.target_success_rate
    max_failures = int(math.floor(num_sims * (1.0 - target) + 1e-12))

    shocks = generate_market_shocks(
        num_simulations=num_sims,
        num_years=num_years,
        seed=plan.monte_carlo.seed,
    )
    pre_growth, post_growth = _precompute_growth_factors(plan, shocks)

    acc_balances, acc_bases = _initial_arrays_usd(plan, num_sims)
    acc_depleted_idx = np.full(num_sims, -1, dtype=np.int64)
    ytd_gains_acc = [np.zeros(num_sims, dtype=np.float64) for _ in plan.people]

    for candidate_idx in range(num_years):
        if int(np.count_nonzero(acc_depleted_idx >= 0)) > max_failures:
            break

        candidate_year = assumptions.start_year + candidate_idx
        candidate_plan = replace(
            plan,
            assumptions=replace(assumptions, retirement_year=candidate_year),
        )
        success_rate, _, _ = _simulate_paths(
            plan=candidate_plan,
            pre_growth=pre_growth,
            post_growth=post_growth,
            num_sims=num_sims,
            num_total_years=num_years,
            start_year_index=candidate_idx,
            initial_balances_usd=acc_balances,
            initial_bases_usd=acc_bases,
            initial_depletion_idx=acc_depleted_idx,
            max_failures=max_failures,
            compute_percentiles=False,
        )
        if success_rate >= target - 1e-12:
            return candidate_year

        _step_accumulation_year_vec(
            plan=plan,
            person_balances=acc_balances,
            person_bases=acc_bases,
            ytd_gains_by_person=ytd_gains_acc,
            pre_growth=pre_growth,
            year_index=candidate_idx,
            first_depletion_idx=acc_depleted_idx,
        )

    return None


def _evaluate_batched_candidates(
    plan: models.RetirementPlan,
    snap_balances: list[list[list[np.ndarray]] | None],
    snap_bases: list[list[list[np.ndarray]] | None],
    post_growth: list[list[np.ndarray]],
    schedules_by_year: list[list[tuple[tuple[float | None, float], ...]]],
    shares: tuple[float, ...],
    active_by_year: list[np.ndarray],
    probes_by_year: list[list[float]],
) -> list[np.ndarray]:
    num_years = len(active_by_year)
    num_people = len(plan.people)
    survived_flat = [
        np.ones(len(probes_by_year[c]) * len(active_by_year[c]), dtype=bool)
        for c in range(num_years)
    ]

    if not any(person.accounts for person in plan.people):
        for c_idx, act in enumerate(active_by_year):
            m = len(act)
            probes = probes_by_year[c_idx]
            if m > 0 and probes:
                surv = survived_flat[c_idx].reshape(len(probes), m)
                for j, val in enumerate(probes):
                    if val > _DUST_EPS:
                        surv[j, :] = False
        return [
            survived_flat[c].reshape(len(probes_by_year[c]), len(active_by_year[c]))
            if len(active_by_year[c]) > 0 and len(probes_by_year[c]) > 0
            else np.empty((0, 0), dtype=bool)
            for c in range(num_years)
        ]

    y_start = next(
        (y for y, a in enumerate(active_by_year) if len(a) > 0 and len(probes_by_year[y]) > 0),
        num_years,
    )
    if y_start >= num_years:
        return [
            survived_flat[c].reshape(len(probes_by_year[c]), len(active_by_year[c]))
            if len(active_by_year[c]) > 0 and len(probes_by_year[c]) > 0
            else np.empty((0, 0), dtype=bool)
            for c in range(num_years)
        ]

    batch_sim_idx = np.empty(0, dtype=np.int64)
    batch_cand_id = np.empty(0, dtype=np.int64)
    batch_local_pos = np.empty(0, dtype=np.int64)
    batch_e_real = np.empty(0, dtype=np.float64)
    batch_balances: list[list[np.ndarray]] = [
        [np.empty(0, dtype=np.float64) for _ in p.accounts] for p in plan.people
    ]
    batch_bases: list[list[np.ndarray]] = [
        [np.empty(0, dtype=np.float64) for _ in p.accounts] for p in plan.people
    ]

    for y in range(y_start, num_years):
        act = active_by_year[y]
        probes = probes_by_year[y]
        if len(act) > 0 and len(probes) > 0:
            s_bal = snap_balances[y]
            s_bas = snap_bases[y]
            assert s_bal is not None and s_bas is not None
            m = len(act)
            k_probes = len(probes)
            total_new = k_probes * m
            new_sim = np.tile(act, k_probes)
            new_cand = np.full(total_new, y, dtype=np.int64)
            new_local = np.arange(total_new, dtype=np.int64)
            new_e = np.repeat(np.asarray(probes, dtype=np.float64), m)
            if len(batch_sim_idx) == 0:
                batch_sim_idx = new_sim
                batch_cand_id = new_cand
                batch_local_pos = new_local
                batch_e_real = new_e
                batch_balances = [
                    [s_bal[p_i][a_i][new_sim] for a_i in range(len(p.accounts))]
                    for p_i, p in enumerate(plan.people)
                ]
                batch_bases = [
                    [s_bas[p_i][a_i][new_sim] for a_i in range(len(p.accounts))]
                    for p_i, p in enumerate(plan.people)
                ]
            else:
                batch_sim_idx = np.concatenate((batch_sim_idx, new_sim))
                batch_cand_id = np.concatenate((batch_cand_id, new_cand))
                batch_local_pos = np.concatenate((batch_local_pos, new_local))
                batch_e_real = np.concatenate((batch_e_real, new_e))
                for p_i, p in enumerate(plan.people):
                    for a_i in range(len(p.accounts)):
                        batch_balances[p_i][a_i] = np.concatenate(
                            (batch_balances[p_i][a_i], s_bal[p_i][a_i][new_sim])
                        )
                        batch_bases[p_i][a_i] = np.concatenate(
                            (batch_bases[p_i][a_i], s_bas[p_i][a_i][new_sim])
                        )

        batch_len = len(batch_sim_idx)
        if batch_len == 0:
            continue

        ytd_gains_by_person = [np.zeros(batch_len, dtype=np.float64) for _ in range(num_people)]
        first_depletion_idx = np.full(batch_len, -1, dtype=np.int64)
        annual_per_person = [batch_e_real * s for s in shares]

        _step_retirement_year_vec(
            plan=plan,
            person_balances=batch_balances,
            person_bases=batch_bases,
            ytd_gains_by_person=ytd_gains_by_person,
            post_growth=post_growth,
            year_index=y,
            first_depletion_idx=first_depletion_idx,
            annual_expenses_real_usd=annual_per_person,
            schedules_override=schedules_by_year[y],
            sim_indices=batch_sim_idx,
        )

        failed_now = first_depletion_idx >= 0
        if np.any(failed_now):
            for c_id, l_pos in zip(batch_cand_id[failed_now], batch_local_pos[failed_now]):
                survived_flat[int(c_id)][int(l_pos)] = False
            keep = ~failed_now
            batch_sim_idx = batch_sim_idx[keep]
            batch_cand_id = batch_cand_id[keep]
            batch_local_pos = batch_local_pos[keep]
            batch_e_real = batch_e_real[keep]
            for p_i, p in enumerate(plan.people):
                for a_i in range(len(p.accounts)):
                    batch_balances[p_i][a_i] = batch_balances[p_i][a_i][keep]
                    batch_bases[p_i][a_i] = batch_bases[p_i][a_i][keep]

    return [
        survived_flat[c].reshape(len(probes_by_year[c]), len(active_by_year[c]))
        if len(active_by_year[c]) > 0 and len(probes_by_year[c]) > 0
        else np.empty((0, 0), dtype=bool)
        for c in range(num_years)
    ]


def maximum_post_retirement_expenses_by_retirement_year_mc(
    plan: models.RetirementPlan,
) -> models.MaxExpenseByRetirementYearResult:
    """
    For each candidate retirement year in [start_year, end_year], solve for the maximum
    combined annual post-retirement spending (in start-year real dollars, display_currency)
    achieving at least `plan.monte_carlo.target_success_rate` through end_year.
    """
    errors = models.validate_plan(plan)
    if errors:
        raise ValueError(" ".join(errors))

    target = plan.monte_carlo.target_success_rate
    all_zero_vol = all(
        acc.volatility_pre_retirement == 0.0 and acc.volatility_post_retirement == 0.0
        for person in plan.people
        for acc in person.accounts
    )
    if all_zero_vol:
        det_res = calculator.maximum_post_retirement_expenses_by_retirement_year(plan)
        return replace(det_res, target_success_rate=target)

    assumptions = plan.assumptions
    rates = plan.currencies
    num_years = assumptions.end_year - assumptions.start_year + 1
    num_sims = plan.monte_carlo.num_simulations
    max_failures = int(math.floor(num_sims * (1.0 - target) + 1e-12))

    shares = calculator.post_retirement_expense_shares(plan)
    configured_real_usd = calculator._configured_annual_post_ret_expense_usd(plan)
    configured_real_display = models.usd_to_currency(configured_real_usd, plan.display_currency, rates)

    shocks = generate_market_shocks(
        num_simulations=num_sims,
        num_years=num_years,
        seed=plan.monte_carlo.seed,
    )
    pre_growth, post_growth = _precompute_growth_factors(plan, shocks)

    acc_balances, acc_bases = _initial_arrays_usd(plan, num_sims)
    acc_depleted_idx = np.full(num_sims, -1, dtype=np.int64)
    ytd_gains_acc = [np.zeros(num_sims, dtype=np.float64) for _ in plan.people]

    retirement_years = tuple(assumptions.start_year + idx for idx in range(num_years))

    is_single_zero_cgt = (
        len(plan.people) == 1
        and len(plan.people[0].accounts) == 1
        and taxes.TAX_REGIMES[plan.people[0].tax_regime].capital_gains_brackets is None
    )
    hk_fast_ok = False
    cost_from_year_start: np.ndarray | None = None
    if is_single_zero_cgt:
        pg = post_growth[0][0]
        cost_arr = np.empty((num_years, num_sims), dtype=np.float64)
        d = np.zeros(num_sims, dtype=np.float64)
        for y_idx in range(num_years - 1, -1, -1):
            c_y = ((1.0 + assumptions.inflation_rate) ** y_idx) / 12.0
            for m in range(11, -1, -1):
                d = c_y + d / pg[y_idx, m]
            cost_arr[y_idx] = d
        if bool(np.all(np.isfinite(cost_arr)) and np.all(cost_arr > 0.0)):
            hk_fast_ok = True
            cost_from_year_start = cost_arr

    schedules_by_year = [
        [
            taxes.effective_capital_gains_schedule_usd(
                ordinary_income_usd=0.0,
                regime_id=person.tax_regime,
                rates=rates,
                inflation_factor=(1.0 + assumptions.inflation_rate) ** y_idx,
            )
            for person in plan.people
        ]
        for y_idx in range(num_years)
    ]

    max_cgt_rate = 0.0
    for person in plan.people:
        cg_brackets = taxes.TAX_REGIMES[person.tax_regime].capital_gains_brackets
        if cg_brackets is not None:
            for b in cg_brackets:
                max_cgt_rate = max(max_cgt_rate, float(b.rate))

    all_pg = [
        post_growth[p_i][a_i]
        for p_i, person in enumerate(plan.people)
        for a_i in range(len(person.accounts))
    ]
    envelope_ok = False
    cost_opt: np.ndarray | None = None
    cost_pess: np.ndarray | None = None
    if all_pg and not hk_fast_ok:
        g_min = all_pg[0]
        g_max = all_pg[0]
        for pg in all_pg[1:]:
            g_min = np.minimum(g_min, pg)
            g_max = np.maximum(g_max, pg)

        c_opt = np.empty((num_years, num_sims), dtype=np.float64)
        d_opt = np.zeros(num_sims, dtype=np.float64)
        for y_idx in range(num_years - 1, -1, -1):
            c_y = ((1.0 + assumptions.inflation_rate) ** y_idx) / 12.0
            for m_idx in range(11, -1, -1):
                d_opt = c_y + d_opt / g_max[y_idx, m_idx]
            c_opt[y_idx] = d_opt

        if len(all_pg) == 1:
            c_pess = c_opt
        else:
            c_pess = np.empty((num_years, num_sims), dtype=np.float64)
            d_pess = np.zeros(num_sims, dtype=np.float64)
            for y_idx in range(num_years - 1, -1, -1):
                c_y = ((1.0 + assumptions.inflation_rate) ** y_idx) / 12.0
                for m_idx in range(11, -1, -1):
                    d_pess = c_y + d_pess / g_min[y_idx, m_idx]
                c_pess[y_idx] = d_pess

        if bool(
            np.all(np.isfinite(c_opt))
            and np.all(c_opt > 0.0)
            and np.all(np.isfinite(c_pess))
            and np.all(c_pess > 0.0)
        ):
            envelope_ok = True
            cost_opt = c_opt
            cost_pess = c_pess

    post_rates = [acc.return_rate_post_retirement for person in plan.people for acc in person.accounts]
    avg_r_post = (sum(post_rates) / len(post_rates)) if post_rates else 0.04

    done: list[bool] = [False] * num_years
    result_usd: list[float | None] = [None] * num_years
    known_failures: list[int] = [0] * num_years
    active_by_year: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(num_years)]
    lo: list[float] = [0.0] * num_years
    hi: list[float] = [0.0] * num_years
    hard_upper: list[float] = [0.0] * num_years
    est: list[float] = [0.0] * num_years
    snap_balances: list[list[list[np.ndarray]] | None] = [None] * num_years
    snap_bases: list[list[list[np.ndarray]] | None] = [None] * num_years

    for candidate_idx in range(num_years):
        pre_failures = int(np.count_nonzero(acc_depleted_idx >= 0))
        if pre_failures > max_failures:
            for rem_c in range(candidate_idx, num_years):
                done[rem_c] = True
                result_usd[rem_c] = None
            break

        alive_mask = acc_depleted_idx == -1
        total_entry_bal = np.zeros(num_sims, dtype=np.float64)
        for acc_list in acc_balances:
            for b in acc_list:
                total_entry_bal += b

        pos_mask = alive_mask & (total_entry_bal > _DUST_EPS)
        zero_bal_count = int(np.count_nonzero(alive_mask & (~pos_mask)))
        kf = pre_failures + zero_bal_count

        if kf > max_failures:
            done[candidate_idx] = True
            result_usd[candidate_idx] = 0.0
        elif hk_fast_ok and cost_from_year_start is not None:
            r = max_failures - kf
            e_vals = total_entry_bal[pos_mask] / cost_from_year_start[candidate_idx, pos_mask]
            done[candidate_idx] = True
            result_usd[candidate_idx] = float(np.partition(e_vals, r)[r]) * (1.0 - 1e-12)
        else:
            act = np.flatnonzero(pos_mask)
            r = max_failures - kf
            pos_bals = total_entry_bal[act]

            if envelope_ok and cost_opt is not None and cost_pess is not None:
                e_low = (1.0 - max_cgt_rate) * (pos_bals / cost_pess[candidate_idx, act])
                e_high = pos_bals / cost_opt[candidate_idx, act]
                lo_bound = float(np.partition(e_low, r)[r]) * 0.995
                hi_bound = float(np.partition(e_high, r)[r]) * 1.005
                fail_mask = e_high < lo_bound
                pass_mask = e_low > hi_bound
                undecided_mask = (~fail_mask) & (~pass_mask)
                kf += int(np.count_nonzero(fail_mask))
                act = act[undecided_mask]
                lo_val = lo_bound
                hu = hi_bound
                est_val = 0.5 * (lo_bound + hi_bound)
            else:
                b_k = float(np.partition(pos_bals, r)[r])
                inf_fac_entry = (1.0 + assumptions.inflation_rate) ** candidate_idx
                safe_inf = inf_fac_entry if inf_fac_entry > 1e-30 else 1e-30
                hu = (12.0 * (b_k * 1.01 + 1.0)) / safe_inf
                est_cost = sum(
                    ((1.0 + assumptions.inflation_rate) ** y_idx) / ((1.0 + avg_r_post) ** (y_idx - candidate_idx))
                    for y_idx in range(candidate_idx, num_years)
                )
                lo_val = 0.0
                est_val = min(hu * 0.5, b_k / max(est_cost, _DUST_EPS))

            snap_balances[candidate_idx] = [[arr.copy() for arr in acc_list] for acc_list in acc_balances]
            snap_bases[candidate_idx] = [[arr.copy() for arr in acc_list] for acc_list in acc_bases]
            known_failures[candidate_idx] = kf
            active_by_year[candidate_idx] = act
            lo[candidate_idx] = lo_val
            hard_upper[candidate_idx] = hu
            hi[candidate_idx] = hu
            est[candidate_idx] = est_val

        if candidate_idx < num_years - 1:
            _step_accumulation_year_vec(
                plan=plan,
                person_balances=acc_balances,
                person_bases=acc_bases,
                ytd_gains_by_person=ytd_gains_acc,
                pre_growth=pre_growth,
                year_index=candidate_idx,
                first_depletion_idx=acc_depleted_idx,
            )

    def apply_batch_results(
        probes_by_year: list[list[float]],
        survived_by_year: list[np.ndarray],
    ) -> None:
        for c in range(num_years):
            if done[c]:
                continue
            act = active_by_year[c]
            m = len(act)
            if m == 0:
                done[c] = True
                result_usd[c] = lo[c]
                continue
            probes = probes_by_year[c]
            if not probes:
                continue
            surv_mat = survived_by_year[c]
            n_fail = m - np.count_nonzero(surv_mat, axis=1)
            passes = (known_failures[c] + n_fail) <= max_failures

            passing_idx = np.flatnonzero(passes)
            j_lo = int(passing_idx[-1]) if passing_idx.size > 0 else None

            start_j = 0 if j_lo is None else (j_lo + 1)
            failing_after = [j for j in range(start_j, len(probes)) if not bool(passes[j])]
            j_hi = failing_after[0] if failing_after else None

            keep_lo = surv_mat[j_lo] if j_lo is not None else np.ones(m, dtype=bool)
            keep_hi = (~surv_mat[j_hi]) if j_hi is not None else np.ones(m, dtype=bool)

            if j_lo is not None:
                lo[c] = probes[j_lo]
                known_failures[c] += int(m - np.count_nonzero(keep_lo))
            if j_hi is not None:
                hi[c] = probes[j_hi]

            active_by_year[c] = act[keep_lo & keep_hi]
            if (hi[c] - lo[c]) <= 5e-5 * max(1.0, hi[c]) or len(active_by_year[c]) == 0:
                done[c] = True
                result_usd[c] = lo[c]
                active_by_year[c] = np.empty(0, dtype=np.int64)

    for _it in range(15):
        if all(done):
            break
        probes_by_year: list[list[float]] = [[] for _ in range(num_years)]
        for c in range(num_years):
            if done[c]:
                continue
            m = len(active_by_year[c])
            k_probes = 1 if m > 64 else max(1, min(31, 64 // max(1, m)))
            if hi[c] == hard_upper[c] and lo[c] > 0.0 and hi[c] > lo[c] * 4.0:
                if lo[c] * 1.25 < hi[c] * 0.99:
                    raw_probes = np.geomspace(lo[c] * 1.25, hi[c] * 0.99, k_probes).tolist()
                else:
                    raw_probes = [0.5 * (lo[c] + hi[c])]
            else:
                raw_probes = np.linspace(lo[c], hi[c], k_probes + 2)[1:-1].tolist()

            filtered: list[float] = []
            prev_v = lo[c]
            for v in raw_probes:
                fv = float(v)
                if prev_v < fv < hi[c]:
                    filtered.append(fv)
                    prev_v = fv
            if not filtered:
                filtered = [0.5 * (lo[c] + hi[c])]
            probes_by_year[c] = filtered

        survived_by_year = _evaluate_batched_candidates(
            plan=plan,
            snap_balances=snap_balances,
            snap_bases=snap_bases,
            post_growth=post_growth,
            schedules_by_year=schedules_by_year,
            shares=shares,
            active_by_year=active_by_year,
            probes_by_year=probes_by_year,
        )
        apply_batch_results(probes_by_year, survived_by_year)

    for c in range(num_years):
        if not done[c]:
            result_usd[c] = lo[c]

    max_expenses_real = tuple(
        None if val is None else models.usd_to_currency(val, plan.display_currency, rates)
        for val in result_usd
    )

    return models.MaxExpenseByRetirementYearResult(
        display_currency=plan.display_currency,
        start_year=assumptions.start_year,
        inflation_rate=assumptions.inflation_rate,
        retirement_years=retirement_years,
        max_annual_expenses_real=max_expenses_real,
        configured_annual_expense_real=configured_real_display,
        target_success_rate=target,
    )
